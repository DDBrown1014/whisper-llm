import json
from pathlib import Path
import unittest


RESULT = Path(__file__).resolve().parents[1] / "results" / "switch133.json"


def reverse_steps(values):
    last, delta = None, None
    for t, (a, b) in enumerate(zip(values, values[1:]), 1):
        if b == a:
            continue
        if last is not None and t - last <= 16 and delta * (b - a) < 0:
            yield t
        last, delta = t, b - a


class Transitions(unittest.TestCase):
    def test_boundary_and_direct(self):
        self.assertEqual(list(reverse_steps([0]*113 + [1]*16 + [0]*17 + [1])), [129])
        self.assertEqual(list(reverse_steps([-1, 1, 0, -1, 1, -1])), [2, 4, 5])
        self.assertEqual(list(reverse_steps([0] * 513)), [])

    def test_records(self):
        r = json.loads(RESULT.read_text(encoding="utf8"))
        self.assertEqual(r["reproduced"], 512)
        for kind, events, net, n in [("live", 56268, 12152, 5564), ("ema", 24274, 11280, 694)]:
            parts = list(r["stats"][kind].values())
            self.assertEqual(sum(p["size"] for p in parts), 44040192)
            for p in parts:
                self.assertEqual(len(p["parts"]), 4)
                for k in ["events", "reverse"]:
                    self.assertEqual(sum(z[k] for z in p["parts"]), p["all"][k])
                self.assertEqual(p["parts"][-1]["vs_initial"], p["all"]["vs_initial"])
                self.assertLessEqual(p["all"]["reverse"], p["all"]["events"]-p["all"]["distinct"])
            for k, expected in [("events", events), ("vs_initial", net), ("four_plus", n)]:
                self.assertEqual(sum(p["all"][k] for p in parts), expected)
        self.assertEqual(sum(p["parts"][1]["vs_initial"] for p in parts), 6647)
        self.assertEqual(sum(r["last_diff"].values()), 2362)

    def test_budget_gate(self):
        r = json.loads(RESULT.read_text(encoding="utf8"))
        late = [w for p in r["stats"]["ema"].values() for w in p["parts"][2:]]
        e, b = (sum(w[k] for w in late) for k in ("events", "reverse"))
        self.assertEqual((e, b), (13109, 300))
        self.assertEqual((e, b), (r["late_events"], r["late_reverse"]))
        self.assertEqual(r["eligible"], e > 0 and b*5 >= e and r["four_plus"] >= 500)
        self.assertFalse(r["eligible"])
