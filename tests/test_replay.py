"""Replay comparison is strict about changed arrays, decisions and missing records."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from proofs import replay


class ReplayComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref, self.run = (Path(tmp.name) / name for name in ("ref", "run"))
        self.ref.mkdir()
        self.run.mkdir()
        (self.run / ".experiment").write_text("Local weight/behavior experiment v1\n")

    def test_scope_and_required_members(self):
        default = set(replay.selection())
        optional = set(replay.selection(whole=True, compiled=True))
        full = replay.selection(full=True, bitext=True)
        self.assertLess(default, optional)
        self.assertLess(optional, set(full))
        self.assertEqual(len(full), len(set(full)))
        self.assertIn("results/space.json", default)
        self.assertIn("results/subject-observed.json", optional)
        self.assertIn("results/receipts.json", full)
        self.assertIn("results/extra-holdout.json", full)
        with self.assertRaises(ValueError):
            replay.selection(bitext=True)
        with self.assertRaises(ValueError):
            replay.audit(self.run, self.run)
        with self.assertRaises(ValueError):
            replay.audit(self.ref, self.run, memory=True, full=True)

    @patch.object(replay, "selection", return_value=["a.json", "b.npz", "c.jsonl"])
    def test_missing_and_changed_records(self, plan):
        for path in (self.ref, self.run):
            (path / "a.json").write_text('{"count": 2, "wall_seconds": 3}')
            np.savez(path / "b.npz", state=np.array([1.5], np.float32))
            (path / "c.jsonl").write_text('{"label":"A"}\n')
        (self.run / "a.json").write_text('{"wall_seconds":0.01,"count":2}')
        np.savez_compressed(self.run / "b.npz", state=np.array([1.5], np.float32))
        same = replay.audit(self.ref, self.run)
        self.assertEqual(same["matched"], 3)
        self.assertEqual(same["observed_sha256"], same["reference_sha256"])
        (self.run / "a.json").write_text('{"count":3}')
        np.savez(self.run / "b.npz", state=np.array([1.5], np.float64))
        (self.run / "c.jsonl").unlink()
        altered = replay.audit(self.ref, self.run)
        self.assertEqual(altered["matched"], 0)
        self.assertEqual(altered["differences"], plan.return_value)
        self.assertEqual(altered["missing"], ["c.jsonl"])
        self.assertNotEqual(altered["observed_sha256"], same["reference_sha256"])

    def test_tensor_contents_names_and_shapes(self):
        path = self.run / "data.npz"
        target = np.array([[0.0, 2.0]], np.float32)
        np.savez(path, z=target)
        original = replay.digest(path)
        for name, array in (
            ("x", target),
            ("z", target.ravel()),
            ("z", -target),
            ("z", np.array([[-0.0, 2.0]], np.float32)),
        ):
            np.savez(path, **{name: array})
            self.assertNotEqual(replay.digest(path), original)

    def test_transport_scope_and_invalid_json(self):
        a = self.ref / "a.json"
        b = self.run / "b.json"
        a.write_text('{"transport":"loopback", "arms":[{"seconds":1,"count":2}]}')
        b.write_text('{"transport":"memory", "arms":[{"count":2}]}')
        self.assertNotEqual(replay.digest(a), replay.digest(b))
        self.assertEqual(replay.digest(a, memory=True), replay.digest(b, memory=True))
        b.write_text('{"count":1,"count":2}')
        with self.assertRaises(ValueError):
            replay.digest(b)
        b.write_text('{"count":NaN}')
        with self.assertRaises(ValueError):
            replay.digest(b)


if __name__ == "__main__":
    unittest.main()
