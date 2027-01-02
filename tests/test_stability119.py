import json
from pathlib import Path
from statistics import mean, stdev
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf8"))


def score(row):
    return sum(row[k]["edits"] * w / row[k]["units"] for k, w in zip(("tw", "en", "cv"), (50, 25, 25)))


class Stability(unittest.TestCase):
    def verify_row(self, row, base):
        groups = [row[k] for k in ("tw", "en", "cv")]
        self.assertEqual([item["clips"] for item in groups], [286, 149, 128])
        self.assertEqual([item["units"] for item in groups], [2221, 3090, 1232])
        for field in row["all"]:
            self.assertEqual(sum(g[field] for g in groups), row["all"][field])
        for key in ("tw", "en", "cv", "all"):
            data = row[key]
            self.assertEqual(data["changed"], data["lower"] + data["higher"])
            self.assertLessEqual(data["changed"], data["clips"])
            self.assertGreaterEqual(data["abs_delta"], data["changed"])
            self.assertGreaterEqual(data["abs_delta"], abs(data["edits"] - base[key]["edits"]))
        self.assertAlmostEqual(row["score"], score(row))
        self.assertAlmostEqual(row["delta"], score(row) - score(base))

    def test_five_replays(self):
        x = read_json("stability119.json")
        self.assertEqual(x["protocol"], 8300732634)
        base, *rows = x["rows"]
        self.assertEqual([row["seed"] for row in rows], list(range(119011, 119016)))
        self.assertEqual([base[k]["edits"] for k in ("tw", "en", "cv")], [341, 419, 235])
        self.assertEqual(base["all"]["changed"], 0)
        for row in x["rows"]:
            self.verify_row(row, base)
            self.assertEqual(row["all"]["cap"], 0)
        for name, stats in x["stats"].items():
            values = [r[name]["edits"] if name in {"tw", "en", "cv"} else
                      r["delta"] if name == "delta" else r["all"][name] for r in rows]
            for key, fn in (("mean", mean), ("min", min), ("max", max), ("sd", stdev)):
                self.assertAlmostEqual(stats[key], fn(values))
        self.assertTrue(all(r["cv"]["wrong"] == 2 and r["all"]["lid_changed"] == 1 for r in rows))
        self.assertEqual([row["all"]["changed"] for row in rows], [156, 148, 151, 163, 153])


    def test_split(self):
        x = read_json("split119.json")
        self.assertEqual(x["protocol"], 8301071996)
        self.assertIs(x["same"], True)
        base, *rows = read_json("stability119.json")["rows"]
        self.assertEqual(len(x["rows"]), len(rows))
        votes = {"within": 0, "pad": 0}
        for pair, full in zip(x["rows"], rows):
            self.assertEqual(pair["seed"], full["seed"])
            changes = {"full": full["all"]["changed"]}
            for side in votes:
                row = pair[side]
                self.assertEqual(row["seed"], pair["seed"])
                self.verify_row(row, base)
                self.assertEqual(row["all"]["cap"], 0)
                changes[side] = row["all"]["changed"]
            for name in ("within_full", "pad_full", "within_pad"):
                a, b = name.split("_")
                neither, left, right, same, opposite = pair[name]
                self.assertGreaterEqual(min(pair[name]), 0)
                self.assertEqual(sum(pair[name]), 563)
                self.assertEqual(left + same + opposite, changes[a])
                self.assertEqual(right + same + opposite, changes[b])
            for a, b in (("within", "pad"), ("pad", "within")):
                votes[a] += 5 * changes[a] >= 6 * changes[b] and changes[a] > changes[b]
        self.assertEqual(votes, x["votes"])
        self.assertEqual([k for k, v in votes.items() if v >= 4], [x["larger"]])
        for side, expected in (("within", 149.6), ("pad", 108.6)):
            self.assertAlmostEqual(mean(p[side]["all"]["changed"] for p in x["rows"]), expected)
        seconds = x["identity"] + x["repeat"] + sum(
            p[side]["wall"] for p in x["rows"] for side in votes
        )
        self.assertAlmostEqual(seconds, 2251.6, places=1)
