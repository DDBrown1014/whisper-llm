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

def check_gpu(rows, summaries):
    """Recompute all GPU percentages from matched counts in each split."""
    indexes = {(r["model"], r["split"]): r for r in rows}
    models = {r["model"] for r in summaries}
    units = {"dev": UNITS, "train_sample": (2222, 3084, 1242)}
    require(len(models) == len(summaries) > 0, "duplicate or missing GPU summary")
    require(len(indexes) == len(rows), "duplicate GPU count")
    require(set(indexes) == {(m, s) for m in models for s in units}, "GPU coverage")
    for score in summaries:
        for split, denominators in units.items():
            r = indexes[score["model"], split]
            points = []
            for key, total, n in zip(GROUPS, denominators, (286, 149, 128)):
                require(int(r[key + "_n"]) == n and int(r[key + "_units"]) == total, "GPU units")
                edits = int(r[key + "_edits"])
                require(edits >= 0, "GPU edit count")
                points.append(100 * edits / total)
            points.append((2 * points[0] + points[1] + points[2]) / 4)
            for field, pct in zip((*GROUPS, "weighted"), points):
                saved = float(score[split + "_" + field + "_pct"])
                require(abs(saved - pct) <= 0.00000051, "GPU score mismatch")
    return len(models)


def saturation(rows):
    """Select steps only on S1. Measure local error on disjoint S2."""
    from statistics import median
    from collections import Counter
    grid = ("88", "94", "100", "106", "112")
    ratios = []
    gains = {p: [] for p in ("S2", "S2tw", "S2en")}
    chosen = Counter()
    enc = {f"encoder.layers.{layer}.{part}" for layer in range(6) for part in
           ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2")}
    dec = {p.replace("encoder.layers", "decoder.layers") for p in enc}
    cross = {p.replace("self_attn.", "encoder_attn.") for p in dec if "self_attn." in p}
    require(len(rows) == 96 and {r["projection"] for r in rows} == enc | dec | cross, "projection set")
    for r in rows:
        require(int(r["bias"]) == int(not r["projection"].endswith(".k_proj")), "bias flag")
        for p in ("U", "V", "S1", *gains):
            low, high, c = (float(r[p + "_" + k]) for k in ("low", "high", "C"))
            require(int(r[p + "_values"]) > 0 and low >= 0 and high >= 0 and low + high <= 1,
                    "activation counts")
            require(math.isfinite(c) and c >= 0, "clipping error")
            if p.startswith("S"):
                estimates = [float(r[p + "_N" + g]) for g in grid]
                require(all(math.isfinite(x) and x >= 0 for x in estimates) and estimates[2] > 0,
                        "invalid projection error")
        require(int(r["S2_values"]) == int(r["S2en_values"]) + int(r["S2tw_values"]), "pooled split")
        require(float(r["V_C"]) > 0, "undefined ratio")
        ratios.append(float(r["U_C"]) / float(r["V_C"]))
        step = min(grid, key=lambda k: float(r["S1_N" + k]))
        chosen[step] += 1
        for p in gains:
            gains[p].append(1 - float(r[p + "_N" + step]) / float(r[p + "_N100"]))
    ratio, gain = median(ratios), median(gains["S2"])
    return dict(R=round(ratio, 8), G=round(gain, 8),
                G_tw=round(median(gains["S2tw"]), 8), G_en=round(median(gains["S2en"]), 8),
                pass_R=sum(x >= 1.10 for x in ratios), pass_G=sum(x >= 0.05 for x in gains["S2"]),
                scale_percent=dict(sorted(chosen.items(), key=lambda t: int(t[0]))),
                train_recalibration=ratio >= 1.10 and gain >= 0.05)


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
    gpu = check_gpu(load_csv("gpu_counts"), load_csv("gpu_gap"))
    diagnostic = saturation(load_csv("saturation"))
    candidates = [r["model"] for r in rows if r["condition"] == "clean"
                  and r["phase"] not in ("baseline","floating_reference") and eligible(r, anchor)]
    info = dict(historical=len(base), checkpoints=len(train), development=len(rows),
                baseline=best["model"], baseline_pct=round(rates(best)[3],6),
                paired=len(paired), gpu_models=gpu, saturation=diagnostic, development_gate_only=candidates)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print("Aggregate checks passed.", info)
        print("No audio or labels loaded. Passing the development gate is not independent validation.")

if __name__ == "__main__":
    main()
