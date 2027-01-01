"""Aggregate aligned, private dev counts. Never reads audio, prompts or model files.

CSV rows must follow the original order within each source. Use --strict-dev to
check the full 563-row shape. An 8,000-resample CI is exploratory after tuning.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

GROUPS = {"twdev": 160, "twreserve": 126, "endev": 80, "reserve_en": 69, "cvdev": 128}
UNITS = (2221, 3090, 1232)
FIELDS = ("group", "position", "units", "baseline", "candidate")


def read_counts(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        table = csv.DictReader(source)
        if tuple(table.fieldnames or ()) != FIELDS:
            raise ValueError("expected " + ",".join(FIELDS))
        out = {g: [] for g in GROUPS}
        for row in table:
            g = row["group"]
            if g not in GROUPS or None in row or not all(
                str(row[k]).isascii() and str(row[k]).isdecimal() for k in FIELDS[1:]
            ):
                raise ValueError(f"bad row {table.line_num}")
            pos, n, ref, new = [int(row[k]) for k in FIELDS[1:]]
            if pos != len(out[g]) or n == 0:
                raise ValueError(f"missing or duplicated position, or zero units at row {table.line_num}")
            out[g].append((n, ref, new))
    return out


def score(totals):
    # Last axis contains denominator and edits (or paired edit difference).
    def pct(x):
        return x[..., 1] * 100.0 / x[..., 0]

    tw = pct(totals[0] + totals[1])
    en = pct(totals[2] + totals[3])
    cv = pct(totals[4])
    return np.stack([tw, en, cv, (2 * tw + en + cv) / 4], axis=-1)


def compare(groups, *, strict=False, seed=970120, draws=8000):
    if set(groups) != set(GROUPS) or draws < 1:
        raise ValueError("five known strata and positive resample count required")
    blocks = []
    for key, count in GROUPS.items():
        a = np.asarray(groups[key])
        if a.ndim != 2 or a.shape[1] != 3 or not len(a) or a.dtype.kind not in "iu":
            raise ValueError(f"{key}: expected nonempty integer triples")
        if strict and len(a) != count:
            raise ValueError(f"{key}: expected {count} rows")
        if (a < 0).any() or (a[:, 0] < 1).any() or (a > 10**7).any():
            raise ValueError(f"{key}: invalid edits or units")
        blocks.append(a.astype(np.int64))
    sums = [a.sum(0) for a in blocks]
    units = tuple(sum(sums[i][0] for i in group) for group in ((0, 1), (2, 3), (4,)))
    if strict and units != UNITS:
        raise ValueError("unexpected development reference counts")
    base, new = (score([s[[0, col]] for s in sums]) for col in (1, 2))
    rng = np.random.default_rng(seed)
    resampled = []
    for a in blocks:
        d = np.column_stack((a[:, 0], a[:, 2] - a[:, 1]))
        # Bound peak memory even if additional examples are added locally.
        chunks = []
        for first in range(0, draws, 256):
            ix = rng.integers(0, len(a), size=(min(256, draws-first), len(a)))
            chunks.append(d[ix].sum(axis=1))
        resampled.append(np.concatenate(chunks))
    ci = np.percentile(score(resampled), [2.5, 97.5], axis=0).T
    difference = np.concatenate([a[:, 2] - a[:, 1] for a in blocks])
    return {
        "metric_order": ["tw", "fleurs", "cv", "weighted"],
        "segments": len(difference), "units": list(map(int, units)),
        "baseline_pct": base.tolist(), "candidate_pct": new.tolist(),
        "delta_pp": (new - base).tolist(), "ci95_pp": ci.tolist(),
        "wins": int((difference < 0).sum()), "ties": int((difference == 0).sum()),
        "losses": int((difference > 0).sum()), "seed": seed, "draws": draws,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--strict-dev", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(read_counts(args.path), strict=args.strict_dev), indent=2))


if __name__ == "__main__":
    main()
