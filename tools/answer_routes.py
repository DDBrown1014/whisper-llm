"""Paired audit of two ASR routes with the same downstream system.

Accept anonymous counts and outcomes only. The caller is responsible for
assigning a result against the fixed topic and reference language. Each row
corresponds to a single pre-existing synthesized question.
"""

from collections import Counter
import numpy as np

BLOCKS = ("support", "close", "neighbor", "unrelated")
LANGS = ("tw", "en")
STATES = ("correct", "wrong", "confirm", "skip")
SEED = 130041


def validate(rows):
    if len(rows) != 240:
        raise ValueError("expected the complete 240 questions")
    counts = Counter()
    for r in rows:
        kind, name, topic = r["block"], r["lang"], r["topic"]
        if name not in LANGS or kind not in BLOCKS:
            raise ValueError("unknown language or block")
        if kind in ("support", "close"):
            if type(topic) is not int or not 0 <= topic < 12:
                raise ValueError("need a topic from 0 through 11")
        elif topic is not None:
            raise ValueError("no positive topic for off-topic questions")
        counts[name, kind, topic] += 1
        if r["detected"] not in LANGS or type(r["units"]) is not int or r["units"] < 1:
            raise ValueError("invalid routing or reference length")
        if len(r["results"]) != 2:
            raise ValueError("expected two routes")
        if r["detected"] == "tw" and r["results"][0] != r["results"][1]:
            raise ValueError("routes must agree on inputs classified as Taiwanese Mandarin")
        for p in r["results"]:
            if p["state"] not in STATES or type(p["edits"]) is not int or p["edits"] < 0:
                raise ValueError("invalid outcome")
            if any(type(p[k]) is not bool for k in ("cap", "blank", "matched", "eligible")):
                raise ValueError("expected boolean audit flags")
            if kind != "support" and (p["matched"] or p["eligible"] or p["state"] == "correct"):
                raise ValueError("a missing answer cannot be correct")
            if p["eligible"] and not p["matched"] or p["state"] == "correct" and not p["eligible"]:
                raise ValueError("correctness requires a supported generation and retrieval")
            if p["state"] == "wrong" and p["matched"]:
                raise ValueError("a correct generation cannot be a wrong release")
            if (p["cap"] or p["blank"]) and (p["matched"] or p["state"] != "skip"):
                raise ValueError("truncated or empty input cannot be released")
            if name != r["detected"] and p["matched"]:
                raise ValueError("wrong-language answer cannot be correct")
    for name in LANGS:
        for kind in BLOCKS:
            if kind in ("support", "close"):
                if any(counts[name,kind,i] != 4 for i in range(12)):
                    raise ValueError("unbalanced topic counts")
            elif counts[name,kind,None] != 12:
                raise ValueError("unbalanced distractors")


def compare(rows, draws=8000):
    validate(rows)
    if type(draws) is not int or draws < 2:
        raise ValueError("expected at least two draws")
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, 12, size=(draws,12))
    report = dict(draws=draws, seed=SEED, order=["single","shared_en"], groups={})
    for lang in (*LANGS, "all"):
        part = [r for r in rows if lang == "all" or r["lang"] == lang]
        def pair(group, metric):
            bits = np.array([[int(p["state"] == metric) for p in r["results"]] for r in group])
            diff = bits[:,1] - bits[:,0]
            out = dict(n=len(group), counts=bits.sum(0).tolist(),
                       gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                       delta_pp=float(diff.mean()*100))
            if all(r["topic"] is not None for r in group):
                by = np.zeros((12,2), np.int64)
                for r,v in zip(group, diff):
                    by[r["topic"]] += [v,1]
                a = by[ix].sum(1)
                out["ci95_pp"] = np.quantile(100*a[:,0]/a[:,1], [.025,.975]).tolist()
            return out
        def table(group):
            return [[sum(r["results"][i]["state"] == s for r in group)
                     for s in STATES] for i in (0,1)]
        pos = [r for r in part if r["block"] == "support"]
        neg = [r for r in part if r["block"] != "support"]
        near = [r for r in neg if r["block"] == "close"]
        penalties = {}
        for key in ("neighbor","unrelated"):
            sub = [r for r in neg if r["block"] == key]
            penalties[key] = pair(sub,"wrong")
        report["groups"][lang] = dict(
            positive=table(pos), negative=table(neg),
            correct=pair(pos, "correct"), incorrect=pair(pos,"wrong"),
            close=pair(near,"wrong"), unsupported=pair(neg,"wrong"),
            all_wrong=pair(part,"wrong"), extra=penalties,
            matched=[sum(r["results"][j]["matched"] for r in pos) for j in (0,1)],
            eligible=[sum(r["results"][j]["eligible"] for r in pos) for j in (0,1)],
            wrong_language=sum(r["lang"] != r["detected"] for r in part),
            shared_calls=sum(r["detected"] == "en" for r in part),
            caps=[sum(r["results"][j]["cap"] for r in part) for j in (0,1)],
            blanks=[sum(r["results"][j]["blank"] for r in part) for j in (0,1)])
        if lang != "all":
            errors = [sum(r["results"][j]["edits"] for r in part) for j in (0,1)]
            report["groups"][lang].update(edits=errors, units=sum(r["units"] for r in part))
    group = report["groups"]["all"]
    checks = {k: group[k]["counts"][1] <= group[k]["counts"][0] for k in ("incorrect","unsupported")}
    checks["correct"] = group["correct"]["counts"][1] >= group["correct"]["counts"][0]+2
    report.update(states=list(STATES), checks=checks, retain=all(checks.values()))
    return report
