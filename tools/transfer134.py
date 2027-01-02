"""Audit incremental releases, given decisions from a frozen two-stage system."""
from collections import Counter
import numpy as np


LANGS = ("tw", "en")
BLOCKS = ("support", "close", "neighbor", "unrelated")
REASONS = ("closed", "unchanged", "name", "absent", "uncertain", "complete")
SEED = 134041


def check(rows):
    counts = Counter()
    for r in rows:
        l, b, t, reason = (r[k] for k in ("lang", "block", "topic", "reason"))
        if l not in LANGS or b not in BLOCKS or reason not in REASONS:
            raise ValueError("class")
        if b in BLOCKS[:2]:
            if type(t) is not int or not 0 <= t < 12:
                raise ValueError("subject")
            counts[l, b, t] += 1
        elif t is not None:
            raise ValueError("no subject in out-of-scope blocks")
        else:
            counts[l, b, None] += 1
        if type(r["before"]) is not bool or r["before"] != (reason != "closed"):
            raise ValueError("release status")
    if len(rows) != 240:
        raise ValueError("row count")
    for l in LANGS:
        for b in BLOCKS[:2]:
            if [counts[l, b, t] for t in range(12)] != [4]*12:
                raise ValueError("topic counts")
        if any(counts[l, b, None] != 12 for b in BLOCKS[2:]):
            raise ValueError("noncard counts")


def audit(rows):
    """Supported releases must be pre-checked for correctness by the caller.

    Topic 0 to 5 denotes the six reference subjects targeted by the check.
    Decisions themselves must use the proposed card, never the reference.
    """
    check(rows)
    index = np.random.default_rng(SEED).integers(0, 12, (8000, 12))

    def table(data, pairing=False):
        c = Counter(r["reason"] for r in data)
        base = len(data) - c["closed"]
        strict = c["unchanged"] + c["complete"]
        relaxed = base - c["absent"]
        out = dict(n=len(data), baseline=base, strict=strict, explicit_only=relaxed,
                   held_name=c["name"], held_uncertain=c["uncertain"], held_absent=c["absent"],
                   unchanged_card=c["unchanged"], confirmed=c["complete"])
        if pairing:
            d = np.zeros(12, np.int64)
            for r in data:
                d[r["topic"]] -= r["reason"] in ("name", "uncertain", "absent")
            if int(d.sum()) != strict - base:
                raise ValueError("inconsistent difference")
            changes = 100*d[index].sum(1)/len(data)
            out.update(difference_pp=100*(strict-base)/len(data),
                       interval_pp=np.quantile(changes, [.025, .975]).tolist())
        return out

    out = {}
    for lang in (*LANGS, "all"):
        g = [r for r in rows if lang == "all" or lang == r["lang"]]
        part = {b: table([r for r in g if r["block"] == b], b in BLOCKS[:2]) for b in BLOCKS}
        part["missing"] = table([r for r in g if r["block"] != "support"])
        for b in BLOCKS[:2]:
            part["six_"+b] = table([r for r in g if r["block"] == b and r["topic"] < 6])
        part["at_four_percent"] = part["missing"]["strict"] * 25 <= part["missing"]["n"]
        out[lang] = part

    def kept(l):
        r = out[l]
        return (r["support"]["strict"] == r["support"]["baseline"] and
                r["missing"]["strict"] <= r["missing"]["baseline"])

    full = out["all"]["missing"]
    return dict(groups=out, passed=all(kept(l) for l in LANGS) and full["baseline"]-full["strict"] >= 4)
