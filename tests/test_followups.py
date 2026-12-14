"""Independent invariants for exact formation, the language model and live alerts."""

import itertools
import json
import math
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
RESULTS = ROOT / "results"
from alarm import ALPHA, HORIZON, P0, P1, Monitor
from evaluate import npz
from fit import inputs, normalize
from stratified import QueueMonitor
from text_space import states


def report(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


class Sequential(unittest.TestCase):
    def test_monitor_against_direct_products(self):
        for errors in itertools.product([0, 1], repeat=6):
            monitor = Monitor(6)
            ratios = np.where(errors, P1 / P0, (1 - P1) / (1 - P0))
            for i, m in enumerate(errors, 1):
                exact = (6 - i + sum(np.prod(ratios[s:i]) for s in range(i))) / 6
                self.assertAlmostEqual(math.exp(monitor.observe(m)), exact, places=10)
            with self.assertRaises(ValueError):
                monitor.observe(0)

    def test_null_expectation(self):
        e = 0.0
        for errors in itertools.product([0, 1], repeat=8):
            m = Monitor(8)
            value = [m.observe(i) for i in errors][-1]
            e += math.exp(value) * P0 ** sum(errors) * (1 - P0) ** (8 - sum(errors))
        self.assertAlmostEqual(e, 1.0, places=10)

    def test_mixture_against_direct_products(self):
        m = QueueMonitor()
        predicted = np.asarray([1, 0, 1, 2, 2, 3, 3, 0, 1, 3])
        observed = np.asarray([1, 1, 1, 2, 3, 0, 3, 1, 2, 3])
        odds = np.where(predicted != observed, P1 / P0, (1 - P1) / (1 - P0))
        for t, (p, y) in enumerate(zip(predicted, observed, strict=True), 1):
            expected = 0
            for j, prior in enumerate([0.5, 0.125, 0.125, 0.125, 0.125]):
                bet = np.where((predicted == j - 1) | (j == 0), odds, 1.0)
                expected += (
                    prior * (HORIZON - t + sum(np.prod(bet[i:t]) for i in range(t))) / HORIZON
                )
            self.assertAlmostEqual(math.exp(m.update(p, y)), expected, places=10)

    def test_constant_sequence(self):
        good, bad = QueueMonitor(), QueueMonitor()
        for _ in range(HORIZON):
            self.assertLess(good.update(2, 2), -math.log(ALPHA))
            bad.update(2, 1)
        self.assertIsNone(good.hit)
        self.assertIsNotNone(bad.hit)
        with self.assertRaises(ValueError):
            good.update(0, 0)

    def test_temporal_alignment(self):
        d = report("stratified")
        for cases in d["runs"].values():
            for method in ["mixture", "aggregate"]:
                stationary = cases["fixed"][method]
                for pair in cases.values():
                    start = np.asarray(pair[method]["example_log10_evidence"])[: d["unchanged"]]
                    np.testing.assert_equal(
                        start, stationary["example_log10_evidence"][: len(start)]
                    )
                    self.assertEqual(
                        sum(pair[method][k] for k in ["before", "later", "no_cross"]), d["orders"]
                    )


class Evidence(unittest.TestCase):
    def test_unseen_text_features(self):
        saved = report("shift")["test"]
        heads = states(ROOT / "data", RESULTS)
        for tag, row in heads.items():
            pred = (row["x"] @ row["w"].T).argmax(1)
            self.assertEqual((pred == row["truth"]).sum(), saved[tag]["matches"])
            self.assertNotEqual(row["w"].shape[1], 2048)

    def test_alternate_system_prompt(self):
        _, x, y, splits = inputs()
        a = npz(ROOT / "data/alternate/features.npz")
        w = npz(ROOT / "data/teacher.npz")["w"]
        alt = npz(ROOT / "data/alternate/teacher.npz")
        np.testing.assert_array_equal(w, alt["w"])
        j = splits["test"]
        pred = (normalize(a["h"])[j] @ w.T).argmax(1)
        np.testing.assert_array_equal((x[j] @ w.T).argmax(1), y[j])
        self.assertEqual(int((pred != y[j]).sum()), report("prompt")["test"]["changed"])
        self.assertEqual(
            int((pred == (y[j] + 1) % 4).sum()), report("prompt")["test"]["followed_rotation"]
        )

    def test_external_summary(self):
        for tag, r in report("external")["methods"].items():
            self.assertEqual(sum(r["per_intent"].values()), r["all"]["matches"], tag)
            self.assertEqual(r["aligned"]["n"] + r["other"]["n"], 432)
        if (RESULTS / "extra-holdout.json").is_file():
            s = report("extra-holdout")
            for tag, row in s["all"].items():
                self.assertEqual(sum(s["intent_matches"][tag]), row["matches"])
                self.assertEqual(row["n"], 864)

    def test_compilation_receipts(self):
        c = report("compiled")
        self.assertTrue(
            all(v["same_fp32_digest"] and v["decision_mismatches"] == 0 for v in c["comparisons"])
        )
        self.assertEqual(sum(v["test_decisions"] for v in c["comparisons"]), 7 * 192)
        f = report("fullgraph")
        self.assertEqual(f["mismatch_total"], 0)
        roots = report("receipts")
        for tag in ["SmolLM3-3B", "theta-3B"]:
            binding = report("binding-" + tag)
            for k in ["expected", "observed_before", "observed_after"]:
                self.assertEqual(roots[tag]["model_root"], binding[k])
            self.assertTrue(binding["wrong_root_rejected"])


@unittest.skipUnless(find_spec("torch"), "install PyTorch for whole-model tests")
class ByteLanguage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from byte_model import settings

        settings()

    def test_no_future_tokens(self):
        import torch

        from byte_model import ByteLM, batch

        net = ByteLM().eval()
        x, _, end = batch([("where is my order?", 0), ("where is my order?", 3)])
        i = int(end[0])
        self.assertEqual(x[0, i], 10)
        self.assertEqual(x[0, i + 1], 65)
        self.assertEqual(x[1, i + 1], 68)
        with torch.inference_mode():
            z = net(x)
        torch.testing.assert_close(z[0, : i + 1], z[1, : i + 1], atol=0, rtol=0)
        self.assertFalse(torch.equal(z[0, i + 1], z[1, i + 1]))

    def test_batch_validation(self):
        from byte_model import batch

        for bad in [[], [("", 0)], [("a" * 95, 0)], [("a\nb", 0)], [("a", 4)]]:
            with self.assertRaises(ValueError):
                batch(bad)

    def test_entire_release_before_behavior(self):
        from byte_model import fingerprint, from_file

        net = from_file(RESULTS / "byte-target.safetensors")
        sha = fingerprint(net.state_dict())
        rec = report("byte-release")
        self.assertEqual(sha, rec["sha256"])
        self.assertEqual(sum(p.numel() for p in net.parameters()), rec["parameters"])
        self.assertEqual(len(net.state_dict()), 16)
        history = report("byte-observed")
        for key in ["base", "alternate"]:
            h = history[key]
            matches = [i for i, d in enumerate(h["sha256"]) if d == sha]
            self.assertEqual(h["checked"], 145)
            self.assertEqual(h["updates"], 144)
            self.assertEqual(h["exact_steps"], matches)
            self.assertEqual([128] if key == "base" else [], matches)

    def test_function_preserving_permutation(self):
        import torch

        from byte_model import batch, fingerprint, from_file
        from byte_space import permute

        net = from_file(RESULTS / "byte-target.safetensors")
        x = batch([("Can I return this?", 1)])[0]
        with torch.inference_mode():
            first = net(x)
            h = fingerprint(net.state_dict())
            changed = permute(net)
            self.assertNotEqual(h, fingerprint(changed.state_dict()))
            torch.testing.assert_close(first, changed(x), rtol=1e-4, atol=2e-5)

    def test_fingerprint_name_shape_and_bits(self):
        import torch

        from byte_model import fingerprint

        w = torch.randn(4, 8)
        original = fingerprint({"test": w})
        for state in [{"test": w.reshape(8, 4)}, {"testx": w}, {"test": w + 0.02}]:
            self.assertNotEqual(original, fingerprint(state))
        self.assertEqual(fingerprint({"a": w, "b": w}), fingerprint({"b": w, "a": w}))
        with self.assertRaises(ValueError):
            fingerprint({"a": w.double()})
        w[0, 0] = torch.inf
        with self.assertRaises(ValueError):
            fingerprint({"a": w})

    @unittest.skipUnless((RESULTS / "byte-space.json").is_file(), "whole-model Theta run pending")
    def test_measured_byte_behavior(self):
        rec = report("byte-space")
        decisions = npz(RESULTS / "byte-decisions.npz")
        for key, r in rec.items():
            for mode in ["byte", "letter"]:
                count = (decisions[key + "_" + mode] == decisions["target_" + mode]).sum()
                self.assertEqual(count, r["matching_" + mode + "s"])
        self.assertTrue(rec["base_128"]["same"])
        self.assertFalse(rec["permuted"]["same"])
        self.assertEqual(rec["base_128"]["matching_bytes"], rec["base_128"]["n_bytes"])
        self.assertFalse(rec["decoded"]["same"])


if __name__ == "__main__":
    unittest.main()
