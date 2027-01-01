"""No audio, weights, SSH or CUDA required."""
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.reference import edits, fuse_logits, prepend_silence, tw4a
from tools import check_results as agg
from tools import paired_counts as paired


class TestMetrics(unittest.TestCase):
    def test_scoring(self):
        self.assertEqual(edits("臺灣，山是", "台灣山市", "zh-TW"), (2, 4))
        self.assertEqual(edits("臺灣", "臺湾", "zh-TW"), (1, 2))
        self.assertEqual(edits("TWO blue birds.", "two birds", "en"), (1, 3))
        self.assertEqual(edits("A", "a b c", "en"), (2, 1))
        self.assertEqual(edits("Don't!", "DONT", "en"), (1, 1))
        with self.assertRaises(ValueError):
            edits("x", "x", "other")

    def test_weights_and_pairs(self):
        blocks = {g: [(10, 2, 2)] for g in paired.GROUPS}
        blocks["twdev"] = [(10, 2, 0)]
        blocks["cvdev"] = [(10, 2, 3)]
        out = paired.compare(blocks, draws=500)
        np.testing.assert_allclose(out["delta_pp"], [-10, 0, 10, -2.5])
        np.testing.assert_allclose(out["ci95_pp"][-1], [-2.5, -2.5])
        self.assertEqual([out[k] for k in ("wins", "ties", "losses")], [1, 3, 1])
        with self.assertRaises(ValueError):
            paired.compare(blocks, strict=True)
        blocks["twdev"] = [(0, 0, 1)]
        with self.assertRaises(ValueError):
            paired.compare(blocks)

    def test_resampling_is_paired(self):
        groups = {g: [(12, 0, 0), (2, 4, 4), (4, 0, 0)] for g in paired.GROUPS}
        stats = paired.compare(groups, draws=300)
        np.testing.assert_array_equal(stats["ci95_pp"], np.zeros((4, 2)))

    def test_repeated_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.csv"
            path.write_text(",".join(paired.FIELDS) + "\ntwdev,0,2,1,0\ntwdev,0,3,1,1\n", encoding="utf8")
            with self.assertRaises(ValueError):
                paired.read_counts(path)

    def test_bad_public_row(self):
        row = agg.load_csv("development")[0]
        for k, v in (("cv_units", 0), ("tw_edits", -1), ("weighted_pct", float("nan")),
                     ("wrong_lang", 564), ("zero_edit", -1)):
            with self.assertRaises(ValueError):
                agg.valid({**row, k: v})

    def test_index(self):
        rows = agg.load_csv("reports")
        self.assertEqual(list(range(1, 155)), [int(r["report_index"]) for r in rows])
        self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", r["local_report_sha256"]) for r in rows))
        self.assertEqual(154, len({r["local_report_sha256"] for r in rows}))


class TestProjection(unittest.TestCase):
    def test_floor_and_saturation(self):
        q, d, y = tw4a([[-12., -0.1, 0.0, 0.49, 0.50, 5.5]], [[1, 1, -1, -1, 1, 0]], .5, [2], [.25])
        np.testing.assert_array_equal(q, [[-7, -1, 0, 0, 1, 7]])
        np.testing.assert_array_equal(d, [[-7]])
        np.testing.assert_array_equal(y, [[-6.75]])

    def test_output_channels(self):
        rng = np.random.default_rng(73)
        x = rng.normal(size=(4, 128)).astype("f4")
        w = rng.integers(-1, 2, size=(32, 128))
        scale = np.arange(1, 33, dtype="f4")
        q, d, y = tw4a(x, w, .25, scale)
        direct = [[sum(int(t) * int(u) for t, u in zip(row, col)) for col in w] for row in q]
        np.testing.assert_array_equal(d, direct)
        np.testing.assert_array_equal(y, np.array(direct) * (.25 * scale))

    def test_invalid_values(self):
        for code, step in ((2, 1), (-2, 1), (0, 0), (1, float("inf"))):
            with self.assertRaises(ValueError):
                tw4a([[0]], [[code]], step, [1])

    def test_audio_boundary(self):
        for n in (12, 479999, 480000):
            audio = np.ones(n, np.int16)
            with_pad = prepend_silence(audio)
            self.assertEqual(len(with_pad), min(n + 2320, 480000))
            np.testing.assert_array_equal(with_pad[-n:], audio)
            self.assertTrue((with_pad[:-n] == 0).all())
        with self.assertRaises(ValueError):
            prepend_silence(np.zeros(480001))

    def test_mask_is_applied_after_fusion(self):
        x = np.full((4, 50258), 2, dtype=np.float32)
        y = np.full_like(x, 4)
        z = fuse_logits(x, y, first_step=True)
        self.assertTrue(np.isneginf(z[:, [220, 50257]]).all())
        self.assertTrue((z[:, 219] == 3).all())
        self.assertTrue((x == 2).all())
        self.assertTrue((fuse_logits(y, x) == 3).all())
        with self.assertRaises(ValueError):
            fuse_logits(y, x[:1])


if __name__ == "__main__":
    unittest.main()
