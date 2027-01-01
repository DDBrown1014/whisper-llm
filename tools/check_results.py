"""Offline verification of public aggregate scores. Standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
GROUPS = ("tw", "fleurs", "cv")
UNITS = (2221, 3090, 1232)

def require(ok, why):
    if not ok:
        raise ValueError(why)

def load_csv(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def rates(row):
    scores = []
    for key, expected in zip(GROUPS, UNITS):
        n, edits = int(row[key + "_units"]), int(row[key + "_edits"])
        require(n == expected and edits >= 0, "invalid counts " + key)
        scores.append(100 * edits / n)
    return (*scores, (2 * scores[0] + scores[1] + scores[2]) / 4)

def valid(row):
    for key, pct in zip((*GROUPS, "weighted"), rates(row)):
        require(abs(float(row[key + "_pct"]) - pct) <= 0.00000051, "score mismatch " + key)
    for key in ("wrong_lang", "length_cap", "zero_edit"):
        require(0 <= int(row[key]) <= 563, "count out of range " + key)

def eligible(candidate, reference):
    require(candidate["condition"] == reference["condition"] == "clean", "wrong comparison condition")
    x, y = rates(candidate)[:3], rates(reference)[:3]
    return (all(a <= b for a, b in zip(x, y)) and any(a < b for a, b in zip(x, y))
            and int(candidate["wrong_lang"]) <= int(reference["wrong_lang"])
            and int(candidate["length_cap"]) == 0)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    base = load_csv("base70")
    rows = load_csv("development")
    paired = load_csv("paired")
    train = load_csv("training")
    for r in base + rows:
        valid(r)
    require(len(base) == len({r["model"] for r in base}) == 70, "historical set changed")
    require(all(r["condition"] == "clean" and int(r["length_cap"]) == 0 for r in base), "historical controls")
    best = min(base, key=lambda r: rates(r)[3])
    require(best["model"] == "othercv143", "historical winner changed")
    index = {(r["model"], r["condition"]): r for r in rows}
    require(len(index) == len(rows), "duplicate (model, condition)")
    anchor = index[best["model"], "clean"]
    require(rates(anchor) == rates(best), "baseline changed")
    checkpoints = {r["model"]: r for r in train}
    require(len(checkpoints) == len(train), "duplicate training row")
    need = {r["model"] for r in base + rows if r["phase"].startswith(("historical", "qat"))}
    require(need == set(checkpoints), "missing or extra training receipt")
    import re
    for r in train:
        for name in ("layers_sha256", "frontend_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", r[name]) is not None, "invalid checksum field")
    seen = set()
    for p in paired:
        key = (p["model"], p["condition"])
        require(key not in seen, "duplicate paired result")
        seen.add(key)
        rr, ref = index[key], index[p["versus"], p["condition"]]
        delta = rates(rr)[3] - rates(ref)[3]
        require(abs(float(p["delta_pp"]) - delta) < 0.00000051, "paired difference mismatch")
        counts = [int(p[k]) for k in ("wins", "ties", "losses")]
        require(min(counts) >= 0 and sum(counts) == 563, "paired denominator")
        lo, hi = float(p["ci025_pp"]), float(p["ci975_pp"])
        require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "invalid interval")
    require(seen == {k for k, r in index.items() if r["phase"] not in ("baseline", "floating_reference")}, "missing pairs")
    for row in load_csv("gpu_gap"):
        for p in ("dev", "train_sample"):
            tw, en, cv, w = [float(row[p + "_" + k + "_pct"]) for k in (*GROUPS,"weighted")]
            require(min(tw, en, cv) >= 0 and abs((2*tw+en+cv)/4-w) < 0.0000011, "GPU weighting")
    candidates = [r["model"] for r in rows if r["condition"] == "clean"
                  and r["phase"] not in ("baseline","floating_reference") and eligible(r, anchor)]
    info = dict(historical=len(base), checkpoints=len(train), development=len(rows),
                baseline=best["model"], baseline_pct=round(rates(best)[3],6),
                paired=len(paired), development_gate_only=candidates)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print("Aggregate checks passed.", info)
        print("No audio or labels loaded. Passing the development gate is not independent validation.")

if __name__ == "__main__":
    main()
