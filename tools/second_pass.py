"""When is a second encoding worth it? Two offline checks, no audio or text.

Without a path: split the published dual-start gain by language and estimate cost.
With a private CSV: score one gate that was frozen before this data was opened.
Columns: group,position,units,baseline,candidate,score,eligible. Run the second
pass if eligible is 1 (routed to English) and score >= threshold. Blind comparators
draw from eligible rows only. There is deliberately no threshold search here.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_results import load_csv, rates
from tools.paired_counts import FIELDS, GROUPS, UNITS

CONDITIONS = ("clean", "near", "office", "difficult", "fan", "crowd")
# KV260, model 143, accelerated build, one run each: (encoder + cross cache, decoder).
SECONDS = {"en": (0.572, 0.501), "tw": (0.653, 0.934)}
METRIC = {"twdev": 0, "twreserve": 0, "endev": 1, "reserve_en": 1, "cvdev": 2}
WEIGHT = np.array([0.5, 0.25, 0.25])


def by_language(rows, model="time98_shift", reference="othercv143"):
    """Weighted scores if only English, or everything, takes the second path.

    `english_only` groups by reference language, so it is exact only when every
    segment is routed correctly. See routing_correction for the remainder.
    """
    index = {(r["model"], r["condition"]): r for r in rows}
    out = {}
    for c in CONDITIONS:
        base, dual = rates(index[reference, c]), rates(index[model, c])
        part = [w * (b - a) for w, a, b in zip(WEIGHT, base, dual)]
        part = [float(x) for x in part]
        out[c] = {"baseline": base[3], "always": dual[3], "english_only": base[3] + part[1] + part[2],
                  "delta_always": sum(part), "delta_english_only": part[1] + part[2],
                  "delta_tw": part[0], "delta_fleurs": part[1], "delta_cv": part[2]}
    return out


def routing_correction(misrouted):
    """Points to add to one condition's `english_only` to follow the real route.

    Each item is (metric, baseline edits, dual edits) for one misrouted segment.
    Chinese sent to English does take the second path; English sent to Chinese does not.
    """
    total = 0.0
    for metric, base, dual in misrouted:
        m = ("tw", "fleurs", "cv").index(metric)
        total += (1 if m == 0 else -1) * (dual - base) * 100 * WEIGHT[m] / UNITS[m]
    return float(total)


def routing_margin(rows, reference="othercv143"):
    """Smallest net edit change on misrouted segments that erases the English-only gain."""
    wrong = {r["condition"]: int(r["wrong_lang"]) for r in rows if r["model"] == reference}
    out = {}
    for c, r in by_language(rows).items():
        edits = {k: math.floor(max(0, -r["delta_english_only"]) * n / (100 * w)) + 1
                 for k, w, n in zip(("tw", "fleurs", "cv"), WEIGHT, UNITS)}
        out[c] = {"wrong_lang": wrong[c], "edits_to_erase_gain": edits}
    return out


def cost(lang, share=1.0):
    """Mean seconds if `share` of inputs take a second path. Serial, estimated."""
    e, d = SECONDS[lang]
    return {"single": e + d, "gate_before_decode": e + d + share * (e + d),
            "gate_after_decode": e + d + share * (e + 2 * d), "front_only": e + d + share * e}


def read_scored(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        table = csv.DictReader(source)
        expected = (*FIELDS, "score", "eligible")
        if tuple(table.fieldnames or ()) != expected:
            raise ValueError("expected " + ",".join(expected))
        out = {g: [] for g in GROUPS}
        for row in table:
            g = row["group"]
            if g not in GROUPS or None in row or not all(
                str(row[k]).isascii() and str(row[k]).isdecimal() for k in FIELDS[1:]
            ):
                raise ValueError(f"bad row {table.line_num}")
            pos, n, ref, new = [int(row[k]) for k in FIELDS[1:]]
            score = float(row["score"] or "nan")
            if pos != len(out[g]) or n == 0 or not math.isfinite(score) or row["eligible"] not in ("0", "1"):
                raise ValueError(f"bad position, units, score or eligible at row {table.line_num}")
            out[g].append((n, ref, new, score, int(row["eligible"])))
    return out


def auc(groups):
    """Chance that an improved eligible segment outscores a worsened one, within each metric."""
    good = pairs = 0.0
    for m in range(3):
        rows = np.array([r for g, k in METRIC.items() if k == m for r in groups[g]], float).reshape(-1, 5)
        d = (rows[:, 2] - rows[:, 1]) * rows[:, 4]
        win, loss = rows[d < 0, 3], rows[d > 0, 3]
        gap = win[:, None] - loss[None]
        good += (gap > 0).sum() + 0.5 * (gap == 0).sum()
        pairs += gap.size
    return good / pairs if pairs else None


def all_rows(rows, threshold, *, seed=970120, draws=8000):
    """Gate value on one metric, counting unchanged segments and the size of each change.

    Rows are (account, units, baseline edits, second-pass edits, score, eligible).
    AUC sees only the sign of changed rows; these figures also see wasted passes and
    large losses. `excess_pp` compares with the same number of passes drawn blindly
    from eligible rows. A row routed to Chinese can never be drawn, so it adds
    reference words but no edit change, whatever its recorded second-pass edits are.
    """
    if not rows or draws < 1 or not math.isfinite(threshold):
        raise ValueError("rows, positive draws and a finite threshold required")
    accounts = {}
    for account, units, base, new, score, eligible in rows:
        if units < 1 or min(base, new) < 0 or not math.isfinite(score) or eligible not in (0, 1):
            raise ValueError("invalid units, edits, score or eligible")
        d, on = (new - base) * eligible, eligible and score >= threshold
        # Eligible, units, extra passes, edit change if always on, edit change if gated.
        accounts.setdefault(account, np.zeros(5))[:] += (eligible, units, on, d, d * on)
    cells = np.array(list(accounts.values()))

    def value(x):
        net, blind = x[..., 4], x[..., 3] * x[..., 2] / np.maximum(x[..., 0], 1)
        return np.stack([100 * net / x[..., 1], 100 * (net - blind) / x[..., 1]], -1)

    total = cells.sum(0)
    rng = np.random.default_rng(seed)
    resampled = np.concatenate([
        value(cells[rng.integers(0, len(cells), (min(256, draws - k), len(cells)))].sum(1))
        for k in range(0, draws, 256)])
    low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
    net, excess = value(total)
    return {"segments": len(rows), "eligible": int(total[0]), "accounts": len(cells),
            "coverage_all": float(total[2] / len(rows)),
            "coverage_eligible": float(total[2] / total[0]) if total[0] else None,
            "net_pp": float(net), "net_ci95_pp": [float(low[0]), float(high[0])],
            "excess_pp": float(excess), "excess_ci95_pp": [float(low[1]), float(high[1])],
            "edits_saved_per_pass": {"gated": float(-total[4] / total[2]) if total[2] else None,
                                     "always": float(-total[3] / total[0]) if total[0] else None}}


def evaluate(groups, threshold, *, strict=False, seed=970120, draws=8000):
    if set(groups) != set(GROUPS) or draws < 1 or not math.isfinite(threshold):
        raise ValueError("five known strata, positive draws and a finite threshold required")
    if any(not groups[g] for g in GROUPS):
        raise ValueError("empty stratum")
    if strict:
        units = tuple(sum(r[0] for g, k in METRIC.items() if k == m for r in groups[g]) for m in range(3))
        if any(len(groups[g]) != n for g, n in GROUPS.items()) or units != UNITS:
            raise ValueError("unexpected development shape")
    rng = np.random.default_rng(seed)
    # Per metric: eligible, units, gated segments, edit change if always on, edit change if gated.
    point, resampled = np.zeros((3, 5)), np.zeros((draws, 3, 5))
    for g, m in METRIC.items():
        a = np.asarray(groups[g], float)
        ok = a[:, 4]
        on, d = (a[:, 3] >= threshold) * ok, (a[:, 2] - a[:, 1]) * ok
        cells = np.column_stack((ok, a[:, 0], on, d, d * on))
        point[m] += cells.sum(0)
        for first in range(0, draws, 256):
            size = min(256, draws - first)
            resampled[first:first + size, m] += cells[rng.integers(0, len(a), (size, len(a)))].sum(1)

    def deltas(x):
        always, gated = (100 * x[..., k] / x[..., 1] for k in (3, 4))
        luck = always * x[..., 2] / np.maximum(x[..., 0], 1)  # same passes, drawn from eligible rows
        return np.stack([(v * WEIGHT).sum(-1) for v in (gated, always, gated - luck)], -1)

    ci = np.percentile(deltas(resampled), [2.5, 97.5], axis=0).T
    names = ("gated_minus_single", "always_minus_single", "gated_minus_random")
    return {"threshold": threshold, "segments": int(point[:, 0].sum()),
            "eligible": dict(zip(("tw", "fleurs", "cv"), point[:, 0].astype(int).tolist())),
            "coverage_eligible": dict(zip(("tw", "fleurs", "cv"), (point[:, 2] / np.maximum(point[:, 0], 1)).tolist())),
            "delta_pp": dict(zip(names, deltas(point).tolist())), "ci95_pp": dict(zip(names, ci.tolist())),
            "auc_win_over_loss": auc(groups), "seed": seed, "draws": draws}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--strict-dev", action="store_true")
    args = parser.parse_args()
    if (args.path is None) != (args.threshold is None):
        parser.error("a private CSV and its frozen --threshold go together")
    if args.path:
        result = evaluate(read_scored(args.path), args.threshold, strict=args.strict_dev)
    else:
        changed = {r["condition"]: [int(r[k]) for k in ("wins", "ties", "losses")]
                   for r in load_csv("paired") if r["model"] == "time98_shift"}
        rows = load_csv("development")
        result = {"dual_start": by_language(rows), "routing_margin": routing_margin(rows), "wins_ties_losses": changed,
                  "estimated_seconds": {k: cost(k) for k in SECONDS}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
