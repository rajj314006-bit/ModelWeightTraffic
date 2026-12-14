"""Offline controls for the optional review statements. No durable authority keys."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from traffic_weights import review


@unittest.skipUnless(importlib.util.find_spec("cryptography"), "Optional cryptography dependency")
class SignedTest(unittest.TestCase):
    def setUp(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        self.key = Ed25519PrivateKey.generate()
        self.public = self.key.public_key().public_bytes_raw().hex()
        home = Path(__file__).resolve().parents[1]
        self.paths = {
            "weights": home / "data/replay/base_128.safetensors",
            "recipe": home / "data/model.json",
        }
        materials = {k: review.material(v) for k, v in self.paths.items()}
        self.statement = dict(
            format=review.FORMAT,
            issued=100,
            expires=200,
            materials=materials,
            test=dict(
                suite="Fixture only",
                criterion="illustrative count",
                method_sha256="c" * 64,
                count=1,
                total=2,
            ),
        )
        self.body = review.sign(self.statement, self.key)

    def test_exact_files_key_time_required(self):
        result = review.verify(self.body, self.public, self.paths, 100)
        self.assertEqual(result["file_count"], 2)
        for t in (99, 200, 201):
            with self.assertRaises(ValueError):
                review.verify(self.body, self.public, self.paths, t)
        for paths in (
            {},
            {"weights": self.paths["weights"]},
            {"recipe": self.paths["weights"], "weights": self.paths["recipe"]},
            dict(self.paths, unreviewed=self.paths["weights"]),
        ):
            with self.assertRaises(ValueError):
                review.verify(self.body, self.public, paths, 150)

    def test_no_open_before_authentication(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        wrong = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
        with patch(
            "traffic_weights.review.material", side_effect=AssertionError("unauthenticated read")
        ):
            with self.assertRaises(ValueError):
                review.verify(self.body, wrong, self.paths, 150)
            modified = json.loads(self.body)
            modified["statement"]["test"]["count"] = 2
            with self.assertRaises(ValueError):
                review.verify(json.dumps(modified).encode(), self.public, self.paths, 150)

    def test_malformed_inputs_rejected(self):
        for body in (b'{"signature":1,"signature":2}', b"x" * 65537, self.body[:-5]):
            with self.assertRaises(ValueError):
                review.verify(body, self.public, self.paths, 150)
        for extra in (
            {"count": True},
            {"total": 0},
            {"count": 3},
            {"criterion": "line\nbreak"},
            {"issuer": "untrusted"},
        ):
            with self.assertRaises(ValueError):
                review.sign(
                    dict(self.statement, test=dict(self.statement["test"], **extra)), self.key
                )

    def test_statement_never_supplies_paths_or_key(self):
        for bad in (
            dict(self.statement, public_key=self.public),
            dict(self.statement, materials={"../escape": self.statement["materials"]["weights"]}),
        ):
            with self.assertRaises(ValueError):
                review.sign(bad, self.key)
