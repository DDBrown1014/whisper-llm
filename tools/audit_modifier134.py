"""One pass over a precommitted bilingual challenge for post-speech vetoes."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
from .audit134 import TOPICS
from .coverage134 import clean
from .modifier134 import inspect


DIGEST = "38734336a6625f7164b6765c0a101ca07fb6098e6cfdc752d0e8e8b4bba54915"


def groups(items):
    if not isinstance(items, list) or len(items) != 120:
        raise ValueError("size")
    bag, ids = defaultdict(dict), set()
    for r in items:
        if type(r) is not dict or set(r) != {"id", "lang", "pair", "topic", "question", "supported"}:
            raise ValueError("columns")
        i, lang, p, t, good = [r[k] for k in ("id", "lang", "pair", "topic", "supported")]
        if type(i) is not int or not 0 < i <= 120 or i in ids:
            raise ValueError("id")
        ids.add(i)
        if t not in TOPICS or lang not in ("tw", "en") or type(p) is not int or p not in range(1, 6):
            raise ValueError("key")
        key = lang, t, p
        q = clean(r["question"], lang)
        if type(good) is not bool or good in bag[key] or not q or len(q) > 400:
            raise ValueError("decision or question")
        bag[key][good] = q
    if len(bag) != 60 or any(set(v) != {True, False} or v[False] == v[True] for v in bag.values()):
        raise ValueError("pairs")
    return bag


def count(cases):
    stats = {}
    n = len(cases)
    for name, veto in [("allow", lambda o: False), ("fields", lambda o: o[0]),
                       ("combined", lambda o: o[0] or o[1] is not None)]:
        tp = sum(not veto(pos) for _, pos, neg in cases)
        fp = sum(not veto(neg) for _, pos, neg in cases)
        both = sum(not veto(pos) and veto(neg) for _, pos, neg in cases)
        stats[name] = dict(supported=tp, unsupported=fp, pairs_correct=both)
    stats["positive_cues"] = dict(Counter(pos[1] for _, pos, neg in cases if pos[1]))
    stats["negative_cues"] = dict(Counter(neg[1] for _, pos, neg in cases if neg[1]))
    stats["pairs"] = n
    return stats


def evaluate(items):
    pairs = groups(items)
    result = {}
    for lang in ("tw", "en"):
        cases = []
        for key, a in sorted(pairs.items()):
            if key[0] != lang:
                continue
            card = frozenset(TOPICS[key[1]][2].split())
            cases.append((key, inspect(a[True], lang, card), inspect(a[False], lang, card)))
        all_rows = count(cases)
        scores = all_rows["combined"]
        forms = {"full": (1, 2), "short": (3, 4), "implicit": (5,)}
        result[lang] = dict(all=all_rows,
            form={k: count([r for r in cases if r[0][2] in subset]) for k, subset in forms.items()},
            subjects={t: count([r for r in cases if r[0][1] == t]) for t in sorted(TOPICS)},
            passed=scores["supported"] == 30 and scores["unsupported"] <= 15,
            at_four_percent=scores["unsupported"] * 25 <= 30)
    return dict(groups=result, eligible=all(v["passed"] for v in result.values()))


def locked(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("digest")
    return evaluate(json.loads(raw))


if __name__ == "__main__":
    import sys
    print(json.dumps(locked(sys.argv[1]), indent=2))
