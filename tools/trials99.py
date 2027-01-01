"""Verify aggregate arithmetic for the gate and QAT trials. No private data needed."""
from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1] / "results"


def load(filename):
    return json.loads((ROOT / filename).read_text(encoding="utf-8"))


def require(test, label):
    if not test:
        raise ValueError(label)


def close(a, b):
    require(math.isclose(a, b, rel_tol=0, abs_tol=1e-9), f"{a} != {b}")


def bounds(pair):
    require(len(pair) == 2 and all(math.isfinite(x) for x in pair)
            and pair[0] <= pair[1], "invalid interval")


def check_gate(g):
    f = g["fit"]
    require(g["training_only"] and g["fit_accounts"] == 1024 and g["threshold"] == .5, "protocol")
    require(f["improve"] + f["worsen"] == f["rows"] == 638, "fit counts")
    require(len(f["mean"]) == len(f["scale"]) == 5 and len(f["coefficients"]) == 6, "features")
    require(set(g["checks"]) == {"clean", "difficult"}, "conditions")
    ok = True
    for r in g["checks"].values():
        n, e, p, u = (r[k] for k in ("segments", "eligible", "passes", "units"))
        require(n == r["accounts"] == 2048 and u == 20998 and 0 < p <= e <= n, "gate sample")
        require(e + r["ineligible"] == n and 0 <= r["wasted"] <= p, "activation")
        require(e == r["improve"] + r["worsen"] + r["eligible_unchanged"], "class counts")
        require(r["valid_draws"] == g["draws"] == 8000 and 0 <= r["auc"] <= 1, "AUC")
        for label in ["ci95", "net_ci95_pp", "excess_ci95_pp", "always_ci95_pp"]:
            bounds(r[label])
        ok &= r["ci95"][0] > .5
        close(p / e, r["coverage_eligible"])
        close(p / n, r["coverage_all"])
        saved = r["baseline_edits"] - r["gated_edits"]
        possible = r["baseline_edits"] - r["always_edits"]
        close(-100 * saved / u, r["net_pp"])
        close(-100 * possible / u, r["always_delta_pp"])
        close(100 * (possible * p / e - saved) / u, r["excess_pp"])
        close(saved / p, r["edits_saved_per_pass"]["gated"])
        close(possible / e, r["edits_saved_per_pass"]["always"])
    require(ok is g["proceed"], "decision")
    return ok


def rates(edits):
    require(len(edits) == 3 and all(isinstance(x, int) and x >= 0 for x in edits), "edits")
    a, b, c = [100 * x / u for x, u in zip(edits, (2221, 3090, 1232))]
    return [a, b, c, (2*a + b + c)/4]


def check_steps(s):
    bank = {"othercv143": rates([341, 419, 235])}
    for m in s["models"]:
        key = m["model"]
        require(key not in bank and m["units"] == [2221, 3090, 1232], "model or denominators")
        require(m["cpu_checks"] == [96, 675840, 14336] and m["selected"] in range(1024, 4097, 1024), "checks")
        require(set(m["weights"]) == {"layers.npz", "frontend.npz"}, "weights")
        for digest in [*m["weights"].values(), m["head_sha256"], s["order"]]:
            require(re.fullmatch("[0-9a-f]{64}", digest), "digest")
        bank[key] = rates(m["edits"])
        require(len(m["rates"]) == 4, "rates")
        for a, b in zip(m["rates"], bank[key]):
            close(a, b)
    want = {("stepclip99", "stepref99"), ("stepclip99", "othercv143"), ("stepref99", "othercv143")}
    require({(p["model"], p["vs"]) for p in s["pairs"]} == want and len(s["pairs"]) == 3, "pairs")
    for p in s["pairs"]:
        require(p["wins"] + p["losses"] + p["ties"] == 563, "paired sample")
        require(len(p["delta_pp"]) == len(p["ci95_pp"]) == 4, "CI count")
        for i, diff in enumerate(p["delta_pp"]):
            close(diff, bank[p["model"]][i] - bank[p["vs"]][i])
            bounds(p["ci95_pp"][i])
    return bank


def check_screens(s):
    teacher, flip = s["clockteach99"], s["flipteach99"]
    t, f = teacher["check"], flip["check"]
    close(t["dual"] - t["single"], t["plain"])
    close(t["dual"] - t["equal_entropy"], t["paired"])
    require(abs(teacher["entropy"][1] - teacher["entropy"][2]) < 1e-6, "matched entropy")
    bounds(t["bounds"])
    require(t["accounts"] == 2048 and t["tokens"] == 30075 and t["bounds"][1] < 0 and teacher["go"], "teacher")
    for k in ["zh", "en", "balanced"]:
        x = f[k]
        close(x["ce"][2] - x["ce"][1], x["correction"])
        bounds(x["bounds"])
    for a, b, both in zip(f["zh"]["ce"], f["en"]["ce"], f["balanced"]["ce"]):
        close((a+b)/2, both)
    require(f["balanced"]["ce"][2] > f["balanced"]["ce"][0] and not flip["go"], "flip stop")


if __name__ == "__main__":
    print("Proceed to dev with the gate", check_gate(load("gate.json")))
    trials = load("trials99.json")
    for key, score in check_steps(trials["steps"]).items():
        print(key, *[f"{v:.4f}" for v in score])
    check_screens(trials["screens"])
    print("Arithmetic passed. Intervals require private paired rows.")
