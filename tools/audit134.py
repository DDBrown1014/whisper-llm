"""Audit a locked set of synthetic paired questions without using its order."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from .coverage134 import FIELDS, clean, parse, score


DIGEST = "f9955802f3ac32e9d1ade1fe90b2d6a1737658f01de5d350b2a5feecbf5ac768"
TOPICS = {
    "lookout": ("橙雲觀景塔", "Ambercloud Tower", "height above_floors below_floors"),
    "hall": ("青紋紀念館", "Blueweave Hall", "city district founding_year"),
    "wharf": ("晴雨碼頭", "Sunrain Wharf", "city district former_use"),
    "park": ("七松公園", "Sevenpine Park", "city district landmark"),
    "fort": ("白鷺堡", "Egret Fort", "predecessor builder start_year"),
    "ravine": ("細雪峽", "Snowdust Gorge", "river rock formation"),
}


def pairs(rows):
    if type(rows) is not list or len(rows) != 120:
        raise ValueError("row count")
    ids, questions, groups = set(), set(), defaultdict(dict)
    for r in rows:
        if type(r) is not dict or set(r) != {"id", "lang", "topic", "pair", "question", "needs"}:
            raise ValueError("columns")
        i, lang, topic, pair = (r[k] for k in ("id", "lang", "topic", "pair"))
        if type(i) is not int or i not in range(1, 121) or i in ids:
            raise ValueError("identifier")
        ids.add(i)
        if lang not in ("tw", "en") or topic not in TOPICS or type(pair) is not int or pair not in range(1, 6):
            raise ValueError("pair key")
        raw = r["needs"]
        if type(raw) is not list or len(raw) != (1 if pair <= 3 else 2) or not all(
                type(a) is str and a in FIELDS for a in raw) or len(set(raw)) != len(raw):
            raise ValueError("fields")
        needs = frozenset(raw)
        a, b, fields = TOPICS[topic]
        name = a if lang == "tw" else b
        available = frozenset(fields.split())
        q = clean(r["question"], lang)
        if q in questions or q.count(clean(name, lang)) != 1 or len(q) > 400:
            raise ValueError("duplicate question, missing name or excessive length")
        questions.add(q)
        missing = needs - available
        key = lang, topic, pair
        good = not missing
        if len(missing) > 1 or good in groups[key]:
            raise ValueError("unbalanced answers")
        groups[key][good] = (q, name, available, needs)
    if len(groups) != 60:
        raise ValueError("incomplete pairs")
    for g in groups.values():
        if len(g) != 2 or len(g[True][3] ^ g[False][3]) != 2:
            raise ValueError("must change one field")
    return groups


def summarize(data):
    if not data or len(data) % 2:
        raise ValueError("empty or unpaired")
    n = len(data) // 2
    frontier = []
    for threshold in [2, 1, 0, -1]:
        yes, no = (sum(r["score"] >= threshold for r in data if r["good"] == good)
                   for good in (True, False))
        frontier.append(dict(threshold=threshold, supported=yes, unsupported=no))
    pos, neg = ([r for r in data if r["good"] == good] for good in (True, False))
    if len(pos) != n or [r["key"] for r in pos] != [r["key"] for r in neg]:
        raise ValueError("pair alignment")
    required = [x for r in pos if r["score"] == 1 for x in r["deletions"]]
    other = [x for r in data for x in r["unrelated"]]
    tp, fp = (frontier[1][k] for k in ("supported", "unsupported"))
    return {
        "pairs": n, "supported_released": tp, "unsupported_released": fp,
        "both_correct": sum(a["score"] == 1 and b["score"] < 1 for a, b in zip(pos, neg)),
        "exact_supported": sum(r["exact"] for r in pos),
        "exact_unsupported": sum(r["exact"] for r in neg),
        "released_and_exact_supported": sum(r["exact"] and r["score"] == 1 for r in pos),
        "uncertain_scores": sum(r["score"] == 0 for r in data),
        "required_deleted": len(required), "still_released": sum(required),
        "unrelated_deleted": len(other), "release_changed": sum(other),
        "frontier": frontier,
        "best_supported_at_4pct": max(z["supported"] for z in frontier if 25*z["unsupported"] <= n),
        "meets": bool(10*tp >= 9*n and fp*25 <= n and required
                      and 25*sum(required) <= len(required) and not any(other)),
    }


def evaluate(rows):
    groups = pairs(rows)
    results = {}
    for lang in ("tw", "en"):
        data = []
        for key, group in sorted(groups.items()):
            if key[0] != lang:
                continue
            for good in (True, False):
                question, name, available, needs = group[good]
                request = parse(question, lang, name)
                decision = score(request, available)
                data.append(dict(key=key, good=good, score=decision, exact=request.fields == needs,
                                 deletions=[score(request, available - {f}) == 1 for f in sorted(needs)],
                                 unrelated=[(score(request, available - {f}) == 1) != (decision == 1)
                                            for f in sorted(available - needs)]))
        results[lang] = dict(
            all=summarize(data),
            single=summarize([r for r in data if r["key"][2] <= 3]),
            compound=summarize([r for r in data if r["key"][2] > 3]),
            by_topic={k: summarize([r for r in data if r["key"][1] == k]) for k in sorted(TOPICS)},
        )
    return {"candidate": all(r["all"]["meets"] for r in results.values()), "languages": results}


def locked(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected fixture digest")
    return evaluate(json.loads(raw))


if __name__ == "__main__":
    import sys
    print(json.dumps(locked(sys.argv[1]), indent=2))
