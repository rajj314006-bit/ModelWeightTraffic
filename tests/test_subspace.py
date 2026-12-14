"""Independent finite checks for the modular rank certificate."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from proofs import subspace as proof


class RankEvidence(unittest.TestCase):
    def test_determinant_versus_permutation_sum(self):
        def expansion(matrix):
            terms = []
            for p in itertools.permutations(range(len(matrix))):
                inversions = sum(v > w for i, v in enumerate(p) for w in p[i + 1 :])
                terms.append(
                    (-1) ** inversions * math.prod(int(matrix[i, j]) for i, j in enumerate(p))
                )
            return sum(terms) % proof.P

        rng = np.random.default_rng(1438)
        for n in range(1, 7):
            for _ in range(6):
                a = rng.integers(-(2**34), 2**34, (n, n), dtype=np.int64)
                if n > 1:
                    a[0, 0] = 2 * proof.P
                self.assertEqual(proof.residue(a), expansion(a))
                a[0] = 0
                self.assertEqual(proof.residue(a), 0)

    def test_exact_scaling_and_rejection(self):
        test = np.array([3 / 8, -7 / 8, 0, 1 / 2], dtype=float)
        np.testing.assert_array_equal(proof.scaled(test, 3), [3, -7, 0, 4])
        for values in (test, np.array([np.inf]), np.array([np.nan]), np.array([2.0**52])):
            with self.assertRaises(ValueError):
                proof.scaled(values, 2)

    def test_dependent_contrasts_cannot_pass(self):
        x, w, _ = proof.load(proof.ROOT / "data")
        w[0] = w[-1]
        with self.assertRaisesRegex(ValueError, "independence"):
            proof.certificate(x, w)

    def test_wrong_matrix_is_rejected(self):
        x, w, y = proof.load(proof.ROOT / "data")
        with self.assertRaisesRegex(ValueError, "ambiguous class"):
            proof.exact_scores(x, w, np.zeros_like(w, dtype="<f4"), y)
