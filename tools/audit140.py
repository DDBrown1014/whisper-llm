"""Run the 140C schedule audit from the repository root with python -m tools.audit140."""
from collections import Counter
import json

from .live_trial import schedule, LANG, ROOMS, FORMAT


def check_one(z, totals):
    assert [x["order"] for x in z] == list(range(1, 151))
    assert len(set(x["case"] for x in z)) == 150
    full = [r for r in z if r["parts"] == 2 and r["answerable"]]
    partial = [r for r in z if r["parts"] == 2 and not r["answerable"]]
    assert len(full) == len(set(r["speaker"] for r in full)) == 20
    assert len(partial) == len(set(r["speaker"] for r in partial)) == 10
    assert len({(r["speaker"], r["room"]) for r in full + partial}) == 30
    assert Counter(r["room"] for r in partial) == dict.fromkeys(ROOMS, 5)
    assert Counter(r["room"] for r in full) == dict.fromkeys(ROOMS, 10)
    room_counts, block_counts = Counter(), Counter()
    for r in partial:
        pos = r["order"] - 1
        slot, block = pos // 6, pos % 6 // 3
        room_counts[slot // 5, r["room"]] += 1
        block_counts[slot // 5, block] += 1
        totals[slot, block] += 1
    assert room_counts == {(i, k): 1 for i in range(5) for k in ROOMS}
    assert block_counts == {(i, k): 1 for i in range(5) for k in (0, 1)}
    for room in ROOMS:
        seq = Counter((r["order"] - 1) % 3 for r in z if r["room"] == room and not r["answerable"])
        assert sorted(seq.values()) == [8, 8, 9]


def run():
    if not __debug__:
        raise RuntimeError("Run this audit with assertions enabled")
    assert FORMAT == "showcase-140c"
    totals = {lang: Counter() for lang in LANG}
    for seed in range(2000):
        trial = schedule(seed)
        assert len(trial) == 300 and len({x["ticket"] for x in trial}) == 300
        for lang in LANG:
            check_one([x for x in trial if x["language"] == lang], totals[lang])
    result = {}
    for lang, counts in totals.items():
        assert len(counts) == 50 and sum(counts.values()) == 20000
        result[lang] = dict(cells=len(counts), n=sum(counts.values()), min=min(counts.values()),
                            max=max(counts.values()), span=[[counts[i, j] for j in (0, 1)] for i in range(25)])
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
