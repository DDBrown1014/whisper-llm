"""Re-evaluate the registered cost/quality decision using aggregate counts only."""
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_results import load_csv, rates, require
from tools.paired_counts import GROUPS
from tools.second_pass import CONDITIONS, by_language, routing_correction

SINGLE = "route98_english"
DUAL = "dual99_english"
METRICS = ("tw", "fleurs", "cv")
N_EN = GROUPS["endev"] + GROUPS["reserve_en"] + GROUPS["cvdev"]
TOTAL = sum(GROUPS.values())


def choose(deltas):
    """Predeclared boundaries, in percentage points, including equality."""
    require(len(deltas) == len(CONDITIONS) and all(map(math.isfinite, deltas)), "need six finite deltas")
    return SINGLE if statistics.mean(deltas) <= -0.43 and max(deltas) <= 0.30 else DUAL


def same(a, b, key):
    require(abs(float(a) - float(b)) <= 0.00000051, "mismatch for " + key)


def verify(rows, errors, dev):
    lookup = {(r["condition"], r["model"]): r for r in rows}
    require(len(rows) == len(lookup) == 12, "route count")
    wrong = {r["condition"]: r for r in errors}
    require(len(errors) == len(wrong) == 6, "condition count")
    split = by_language(dev)
    baselines = {r["condition"]: r for r in dev if r["model"] == "othercv143"}
    both = {r["condition"]: r for r in dev if r["model"] == "time98_shift"}
    changes = {SINGLE: [], DUAL: []}
    corrections = {}
    for cond in CONDITIONS:
        base, b, w = baselines[cond], both[cond], wrong[cond]
        count = [int(w[key + "_wrong"]) for key in METRICS]
        delta = [int(w[key + "_delta"]) for key in METRICS]
        require(all(v >= 0 for v in count) and sum(count) == int(base["wrong_lang"]), "language totals")
        require(all(n or d == 0 for n, d in zip(count, delta)), "unexpected error on empty stratum")
        on = N_EN + count[0] - sum(count[1:])
        require(0 <= on <= TOTAL, "invalid routed count")
        offset = routing_correction([(name, max(0, -d), max(0, d)) for name, d in zip(METRICS, delta)])
        corrections[cond] = offset
        for model in changes:
            r = lookup[cond, model]
            score = rates(r)[3]
            change = score - split[cond]["baseline"]
            same(score, r["weighted_pct"], "weighted")
            same(split[cond]["baseline"], r["baseline_pct"], "baseline")
            same(change, r["delta_pp"], "delta")
            require(int(r["wrong_lang"]) == sum(count), "language")
            require(int(r["second_encoder"]) == on and
                    int(r["second_decoder"]) == (on if model == DUAL else 0), "activation")
            require(all(0 <= int(r[k]) <= TOTAL for k in ("zero_edit", "length_cap", "wins", "ties", "losses")), "segments")
            require(sum(int(r[k]) for k in ("wins", "ties", "losses")) == TOTAL, "paired total")
            lo, hi = float(r["ci025_pp"]), float(r["ci975_pp"])
            require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "interval")
            if not count[0]:
                require(int(r["tw_edits"]) == int(base["tw_edits"]), "TW invariant")
            if model == DUAL:
                same(r["reference_language_estimate_pct"], split[cond]["english_only"], "reference routing")
                same(split[cond]["english_only"] + offset, score, "actual routing")
                for j, name in enumerate(METRICS):
                    k = name + "_edits"
                    expected = int(base[k]) + delta[j] if j == 0 else int(b[k]) - delta[j]
                    require(int(r[k]) == expected, "misrouting correction " + name)
            changes[model].append(change)
    all_paths = statistics.mean(x["delta_always"] for x in split.values())
    return {"candidate": choose(changes[SINGLE]), "correction_pp": corrections,
            "delta_pp": {k: {"mean": statistics.mean(v), "worst": max(v)} for k, v in changes.items()},
            "retained_fraction": statistics.mean(changes[DUAL]) / all_paths if all_paths else None}


if __name__ == "__main__":
    print(json.dumps(verify(load_csv("routes"), load_csv("routing_errors"), load_csv("development")), indent=2))
