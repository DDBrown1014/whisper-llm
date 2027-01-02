"""Compare the scale of proposed targets with older counts, without estimating live outcomes."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def bottleneck(counts):
    """One-way vetoes can only lose matches on a fixed speech/generation path."""
    n = counts["correct"]["n"]
    missing = counts["unsupported"]["n"]
    correct = counts["correct"]["counts"][0]
    unsupported = counts["unsupported"]["counts"][0]
    matching, available = counts["matched"][0], counts["eligible"][0]
    if any(type(i) is not int for i in [n, missing, correct, unsupported, matching, available]):
        raise ValueError("expected integer counts")
    if not (n > 0 and missing > 0 and 0 <= correct <= available <= matching <= n
            and 0 <= unsupported <= missing):
        raise ValueError("inconsistent stage counts")
    need = (90 * n + 99) // 100
    cap = 4 * missing // 100
    return dict(n=n, missing=missing, matching=matching, available=available,
                correct=correct, unsupported=unsupported, equivalent_goal=need, equivalent_cap=cap,
                needed_correct=max(0, need - correct), need_new_matches=max(0, need - matching),
                need_new_eligible=max(0, need - available), need_blocked=max(0, unsupported - cap))


def comparison():
    d = json.loads((HERE / "results/route130.json").read_text(encoding="utf8"))
    if d["order"][0] != "single":
        raise ValueError("wrong speech configuration")
    return {lang: bottleneck(d["groups"][lang]) for lang in ("tw", "en")}


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2))
