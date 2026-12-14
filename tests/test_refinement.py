"""Control the information available at each certificate round."""

from __future__ import annotations

import json
import unittest

import numpy as np

from progressive import broadcast, certify, refine
from progressive.estimate import EVIDENCE


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.w, _ = certify.inputs()
        cls.data = json.loads((EVIDENCE / "broadcast.json").read_text())
        cls.order = bytes(cls.data["order"])

    def test_unconditional_initial_certificates_need_no_requests(self):
        prefix, _ = refine.publisher(self.w)
        rows = np.array(self.data["results"]["natural"]["certified_at"]) == 0
        few = self.x[rows][:5]
        answer = refine.client(few, prefix, lambda _: self.fail("Already certified"), "adaptive")
        self.assertEqual(len(answer["trace"]), 1)
        self.assertEqual(answer["trace"][0]["certified"], 5)

    def test_different_inputs_same_broadcast(self):
        prefix, body = broadcast.publish(self.w, self.order)
        self.assertEqual(body[:128], self.order)
        self.assertEqual(set(self.order), set(range(128)))
        for row in (slice(0, 5), slice(-6, None)):
            view = broadcast.replay(self.x[row], prefix, body, True)
            for field in ("certified_at", "decisions"):
                self.assertEqual(view[field], self.data["results"]["public"][field][row])
            self.assertTrue(all(s["up"] == 0 for s in view["trace"]))

    def test_bad_order_or_truncated_replies_fail(self):
        with self.assertRaises(ValueError):
            broadcast.publish(self.w, bytes(128))
        prefix, serve = refine.publisher(self.w)
        for bad in (b"", bytes([2] * 8), bytes(range(121, 129))):
            with self.assertRaises(ValueError):
                serve(bad)
        cases = np.array(self.data["results"]["natural"]["certified_at"]) > 0
        with self.assertRaises(ValueError):
            refine.client(self.x[cases][:1], prefix, lambda _: b"", "adaptive")

    def test_byte_accounting_and_monotonicity(self):
        for filename in ("broadcast", "refinement"):
            data = json.loads((EVIDENCE / (filename + ".json")).read_text())
            for result in data["results"].values():
                seen = set()
                for i, step in enumerate(result["trace"]):
                    self.assertEqual(step["certified"], sum(t <= i for t in result["certified_at"]))
                    self.assertEqual(step["down"] + step["up"], step["combined"])
                    self.assertFalse(seen.intersection(step["blocks"]))
                    seen.update(step["blocks"])
                self.assertEqual(result["trace"][-1]["certified"], 192)
                self.assertEqual(seen, set(range(128)))
