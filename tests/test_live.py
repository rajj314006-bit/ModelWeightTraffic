"""Integration boundaries for a native build triggered by an exact local hit."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]

import check_embedding
import compile_model
import on_match
import probe_native

import writing_audit
from byte_model import fingerprint, from_file, settings

REPLAY = ROOT / "data" / "replay"
R = ROOT / "results"


class BuildBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings()

    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.path = Path(base.name) / "hit"

    def test_mismatched_checkpoint_never_builds(self):
        with patch.object(compile_model, "aoti_compile_and_package") as compiler:
            for bad in ["base_127", "base_129", "alternate_128", "subject-receiver"]:
                with self.subTest(file=bad), self.assertRaisesRegex(ValueError, "differs"):
                    compile_model.build(
                        "queue", self.path, snapshot=REPLAY / (bad + ".safetensors")
                    )
            compiler.assert_not_called()
            self.assertFalse(self.path.exists())

    def test_hook_cannot_accept_an_unregistered_hit(self):
        model = from_file(REPLAY / "subject-changed.safetensors")
        digest = json.loads((R / "subject-release.json").read_text())["sha256"]
        with (
            patch.object(on_match, "worker") as worker,
            self.assertRaisesRegex(ValueError, "blocked"),
        ):
            on_match.invoke("subject", digest, 192, model, self.path, None)
        worker.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_wrong_native_checksum_refuses_load(self):
        self.path.mkdir()
        (self.path / "receiver.pt2").write_bytes(b"nonexecutable example")
        with (
            patch.object(probe_native, "aoti_load_package") as loader,
            self.assertRaisesRegex(ValueError, "stopping before native load"),
        ):
            probe_native.run(self.path, "0" * 64, "Check order")
        loader.assert_not_called()

    def test_no_build_on_a_miss(self):
        digest = json.loads((R / "byte-release.json").read_text())["sha256"]
        miss = dict(events=512, passes=9, sha256=["0" * 64], target=digest)
        with (
            patch.object(on_match, "observe", return_value=miss),
            patch.object(on_match, "worker") as worker,
        ):
            report = on_match.run("queue", self.path, True, Path("no-encoder"))
        worker.assert_not_called()
        self.assertEqual(report["exact_updates"], [])
        self.assertEqual(report["builds"], [])
        self.assertFalse(report["trajectory_matches_recording"])
        self.assertEqual({p.name for p in self.path.iterdir()}, {"trajectory.json", "summary.json"})

    def test_missing_callback_detected(self):
        digest = json.loads((R / "byte-release.json").read_text())["sha256"]
        with patch.object(on_match, "observe", return_value=dict(target=digest, sha256=[digest])):
            with self.assertRaisesRegex(RuntimeError, "history"):
                on_match.run("queue", self.path)
        self.assertFalse((self.path / "summary.json").exists())

    def test_encoded_candidate_identity_and_alignment(self):
        for task, stem, tag, key in [
            ("queue", "byte", "base_128", "base_128"),
            ("subject", "subject", "subject-receiver", "z"),
        ]:
            net, digest = compile_model.load_received(
                task, snapshot=REPLAY / (tag + ".safetensors")
            )
            self.assertEqual(fingerprint(net.state_dict()), digest)
            with np.load(R / (stem + "-latents.npz"), allow_pickle=False) as archive:
                z = archive[key]
            summary = check_embedding.comparison(task, digest, z)
            self.assertTrue(summary["identical_token_bytes"])
            self.assertAlmostEqual(summary["ordered_cosine"], 1.0)
            self.assertEqual(summary["max_abs_difference"], 0)
            altered = check_embedding.comparison(task, digest, z[::-1])
            self.assertFalse(altered["identical_token_bytes"])
            with self.assertRaises(ValueError):
                check_embedding.comparison(task, "0" * 64, z)
            with self.assertRaises(ValueError):
                check_embedding.comparison(task, digest, z[:-1])

    def test_model_has_no_access_to_reply(self):
        text = "Résumé of my billing issue"
        ids, position = compile_model.prepare(text)
        self.assertEqual(tuple(ids.shape), (1, 128))
        self.assertEqual(ids[0, : position + 1].tolist(), [2, *text.encode(), 10])
        self.assertFalse(torch.any(ids[0, position + 1 :]))
        for invalid in ["", "a\nb", "π" * 48, "x\0", "x\x02"]:
            with self.assertRaises(ValueError):
                compile_model.prepare(invalid)


class FreeTextAudit(unittest.TestCase):
    def test_weighted_resampling(self):
        # Two different cluster sizes. The combined rate is 1/4, not 1/2.
        counts = np.array([1, 0])
        sizes = np.array([1, 3])
        draws = np.array([[0, 0], [1, 0], [1, 1]])
        values = writing_audit.paired_interval(counts, sizes, draws)
        self.assertEqual(values["estimate"], 0.25)
        self.assertAlmostEqual(values["lower"], 0.0125)
        self.assertAlmostEqual(values["upper"], 0.9625)
        with self.assertRaises(ValueError):
            writing_audit.paired_interval(counts, np.array([0, 3]), draws)

    def test_published_resampling(self):
        expected = json.loads((R / "subject-audit.json").read_text())
        actual = writing_audit.assemble(ROOT / "data", R)
        self.assertEqual(actual["prefix_hits"], expected["prefix_hits"])
        for name, comparison in expected["fixed_context"].items():
            for field in ("bits_per_byte", "accuracy", "other_matches"):
                for k, v in comparison[field].items():
                    self.assertAlmostEqual(actual["fixed_context"][name][field][k], v, places=9)
