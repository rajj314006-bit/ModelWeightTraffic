"""Controlled service-side score release and incremental interpolation."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cooperative as c
from fit import digest
from traffic import compact, request, score_response


class ScoreProtocol(unittest.TestCase):
    def test_validate_scores_and_order(self):
        rows = [{"rid": "r1", "text": "Late package"}, {"rid": "r2", "text": "Wrong size"}]
        values = [2.25, -4, 1, 0]
        good = score_response("r1", values)
        q = request(rows[0])
        np.testing.assert_array_equal(c.lower(rows, 0, q, good), values)
        bad = [
            b"{}",
            b'{"id":"r1","id":"r1","A":"1","B":"0","C":"0","D":"0"}',
            score_response("r2", values),
            score_response("r1", [np.inf, 0, 0, 0]),
            score_response("r1", [np.nan, 0, 0, 0]),
            score_response("r1", [1.1, 0, 0, 0]),
            compact(dict(id="r1", A="1", B="0", C="0", D=0)),
        ]
        for b in bad:
            with self.assertRaises(ValueError):
                c.lower(rows, 0, q, b)
        with self.assertRaises(ValueError):
            c.lower(rows, 1, q, good)
        with self.assertRaises(ValueError):
            c.lower(rows, 0, q, good, status=401)
        with self.assertRaises(ValueError):
            c.lower(rows, 0, q, good, mime="text/plain")

    def test_shared_basis_vs_three_batch_solutions(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(12, 31))
        targets = rng.normal(size=(12, 4))
        learner = c.Interpolator(*features.shape)
        for i, (x, y) in enumerate(zip(features, targets, strict=True), 1):
            z = learner.admit(x, y)
            prior = targets[:i]
            hard = np.eye(4)[prior.argmax(1)]
            for j, t in enumerate((prior, hard, 2 * prior)):
                expected = c.publish(features[:i], t)
                np.testing.assert_allclose(z[j], expected, atol=1e-7, rtol=1e-5)
                np.testing.assert_allclose(
                    features[:i] @ learner.weights[j].T, c.center(t), atol=1e-12
                )
            np.testing.assert_array_equal(2 * z[0], z[2])

    def test_dependent_row_rejected_before_mutation(self):
        state = c.Interpolator(3, 4)
        x = np.array([1.0, 0, 0, 0])
        y = np.array([2.0, 1, 0, 3])
        before = state.admit(x, y)
        with self.assertRaises(ValueError):
            state.admit(-2 * x, y)
        self.assertEqual(state.count, 1)
        np.testing.assert_array_equal(state.weights.astype("f4"), before)
        with self.assertRaises(ValueError):
            c.publish(np.stack((x, x)), np.stack((y, y)))

    def test_tls_and_memory_produce_the_same_scores(self):
        rng = np.random.default_rng(962)
        x = rng.normal(size=(8, 2048))
        y = rng.normal(size=(8, 4)).astype("f4").astype(float)
        rows = [dict(rid=str(i), text="Synthetic request " + str(i)) for i in range(len(x))]
        replies = {str(i): list(yi) for i, yi in enumerate(y)}
        target = digest(c.publish(x, y))
        lhs = c.replay(rows, x, replies, target)
        rhs = c.replay(rows, x, replies, target, https=False)
        np.testing.assert_array_equal(lhs[0], rhs[0])
        self.assertEqual(lhs[1:], rhs[1:])
        self.assertEqual(len(lhs[1][0]), 9)

    def test_recorded_inputs_and_controls(self):
        result = ROOT / "results"
        record = json.loads((result / "cooperative.json").read_text())
        with np.load(result / "cooperative.npz", allow_pickle=False) as src:
            w = src["scores"]
            self.assertEqual(record["registration"], digest(w))
            self.assertEqual(w.tobytes(), src["target"].tobytes())
            np.testing.assert_array_equal(2 * w, src["doubled"])
            self.assertEqual(src["trajectories"].shape, (3, 513))
            for k, n, steps in [("scores", 191, [512]), ("winner", 170, []), ("doubled", 191, [])]:
                arm = record["arms"][k]
                self.assertEqual(arm["counts"]["test"]["matches"], n)
                self.assertEqual(arm["hit_steps"], steps)
