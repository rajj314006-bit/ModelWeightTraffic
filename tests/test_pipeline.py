"""Unit and integration checks for the published fixture. No external calls."""

import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import demo
from evaluate import npz
from fit import POLICIES, SIZES, digest, inputs, normalize, order_train, ordered_fit, permute, ridge
from forecast import causal_predictions
from messages import messages
from release import Receiver, canonical
from traffic import PATH, Compiler, compact, replay, request, response
from transfer import Manifest, package, verify
from uncertainty import candidate_sets, margin_check

DATA = ROOT / "data"
RESULTS = ROOT / "results"


class Traffic(unittest.TestCase):
    def setUp(self):
        self.rows = messages()[:5]
        self.a = self.rows[0]
        self.c = Compiler({r["rid"]: r["text"] for r in self.rows})
        self.args = [
            "POST",
            PATH,
            200,
            "application/json",
            request(self.a),
            response(self.a["rid"], "B"),
        ]

    def test_malformed_rejected_without_burning_id(self):
        for i, values in enumerate(
            [
                ("PUT", "GET"),
                ("/unknown",),
                (403, 201),
                ("text/html",),
                (
                    b"not JSON",
                    b"\x80",
                    b"{}",
                    b"a" * 1025,
                    b'{"id":"x","id":"x","ticket":"t"}',
                    compact({"id": self.a["rid"], "ticket": self.a["text"], "extra": "field"}),
                    compact({"id": self.a["rid"], "ticket": "changed"}),
                ),
                (
                    response("wrong", "B"),
                    response(self.a["rid"], "AA"),
                    response(self.a["rid"], ""),
                    response(self.a["rid"], "Z"),
                    compact({"id": self.a["rid"], "queue": 3}),
                    b'{"id":"x","queue":[]}',
                    b'{"queue":"B"}',
                ),
            ]
        ):
            for val in values:
                with self.subTest(field=i, value=repr(val)[:28]):
                    a = self.args.copy()
                    a[i] = val
                    with self.assertRaises(ValueError):
                        self.c.lower(*a)
        self.assertEqual(self.c.lower(*self.args).sequence, 0)
        with self.assertRaises(ValueError):
            self.c.lower(*self.args)

    def test_reorder_by_id(self):
        for i, r in enumerate(reversed(self.rows)):
            e = self.c.lower(*self.args[:4], request(r), response(r["rid"], "D"))
            self.assertEqual((e.sequence, e.feature_key, e.answer), (i, r["rid"], 3))

    def test_tls_equivalence(self):
        a = {r["rid"]: "A" for r in self.rows}
        b = {r["rid"]: "C" for r in self.rows}
        same, sz1 = replay(self.rows, a, https=False)
        actual, sz2 = replay(self.rows, a, https=True)
        changed, sz3 = replay(self.rows, b, https=True)
        self.assertEqual(same, actual)
        self.assertEqual(sz1, sz2)
        self.assertEqual(sz1, sz3)
        self.assertTrue(all(x.answer != y.answer for x, y in zip(actual, changed, strict=True)))

    def test_train_cannot_use_test(self):
        tr = messages()[:512]
        c = Compiler({r["rid"]: r["text"] for r in tr})
        r = next(q for q in messages() if q["split"] == "test")
        with self.assertRaises(ValueError):
            c.lower(*self.args[:4], request(r), response(r["rid"], "A"))

    def test_intent_groups_disjoint(self):
        r = messages()
        self.assertEqual(len(r), 896)
        self.assertEqual(len({a["text"] for a in r}), 896)
        g = {}
        for a in r:
            g.setdefault(a["intent"], []).append(a)
        self.assertEqual(len(g), 224)
        for group in g.values():
            self.assertEqual(len(group), 4)
            self.assertEqual(len({a["split"] for a in group}), 1)
            self.assertEqual(len({a["variant"] for a in group}), 4)


class Readout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.x, cls.y, cls.p = inputs()
        cls.w = npz(RESULTS / "heads.npz")

    def test_small_primal_and_dual(self):
        gen = np.random.default_rng(761)
        x = gen.normal(size=(35, 9))
        y = gen.integers(0, 4, len(x))
        sol = np.linalg.solve(x.T @ x + 0.1 * np.eye(9), x.T @ (np.eye(4)[y] - 0.25))
        np.testing.assert_allclose(ridge(x, y), sol.T, atol=1e-7)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            normalize(np.array([np.nan]))
        with self.assertRaises(ValueError):
            ridge(self.x[:1], np.array([-1]))
        with self.assertRaises(ValueError):
            ridge(self.x[:1], np.array([4]))
        with self.assertRaises(ValueError):
            ridge(self.x[:1], np.array([1]), lam=0)
        with self.assertRaises(ValueError):
            ridge(self.x[:1], np.array([1.0]))
        with self.assertRaises(ValueError):
            digest(np.zeros((1, 4)))
        with self.assertRaises(ValueError):
            digest(np.full((4, 2048), np.inf))

    def test_final_order_invariance(self):
        tr = self.p["train"]
        expected = self.w["fit_ABCD"]
        for seed in range(3):
            w = ordered_fit(self.x, self.y, order_train(tr, seed))
            np.testing.assert_allclose(w, expected, atol=2e-6)
        self.assertNotEqual(digest(expected), digest(self.w["native_ABCD"]))

    def test_permutations_and_weight_symmetry(self):
        x = self.x[self.p["test"]]
        w = self.w["native_ABCD"]
        true = (x @ w.T).argmax(1)
        np.testing.assert_array_equal(true, self.y[self.p["test"]])
        for key in ["native_centered", "native_shifted", "native_scaled"]:
            self.assertNotEqual(digest(w), digest(self.w[key]))
            np.testing.assert_array_equal(true, (x @ self.w[key].T).argmax(1))
        for policy in POLICIES:
            expected = np.array(["ABCD".index(t) for t in policy])[true]
            np.testing.assert_array_equal((x @ permute(w, policy).T).argmax(1), expected)

    def test_replay_results(self):
        for basis, matches in [("shared", 182), ("independent", 142)]:
            out = demo.run(basis)
            self.assertEqual(out["matches_selected_stream"], matches)
            shifted = demo.run(basis, 512, "rotate")
            self.assertEqual(shifted["matches_selected_stream"], matches)
        self.assertEqual(demo.run("shared", 8)["matches_selected_stream"], 133)

    def test_no_heldout_fit(self):
        tr = self.p["train"]
        hacked = self.y.copy()
        hacked[self.p["test"]] = (hacked[self.p["test"]] + 1) % 4
        hacked[self.p["reference"]] = (hacked[self.p["reference"]] + 1) % 4
        np.testing.assert_array_equal(
            ordered_fit(self.x, self.y, tr), ordered_fit(self.x, hacked, tr)
        )

    def test_all_reported_digests(self):
        recorded = json.loads((RESULTS / "digests.json").read_text())
        self.assertEqual(len(set(recorded.values())), 215)
        self.assertEqual(recorded, {k: digest(w) for k, w in self.w.items()})
        self.assertEqual(digest(self.w["native_ABCD"].astype(">f4")), recorded["native_ABCD"])

    def test_no_lookahead(self):
        order = order_train(self.p["train"], 3)
        answers = self.y[order].copy()
        changed = answers.copy()
        changed[267:] = (changed[267:] + 1) % 4
        a, _ = causal_predictions(self.x, order, answers, self.w["ref_ABCD"])
        b, _ = causal_predictions(self.x, order, changed, self.w["ref_ABCD"])
        for key in a:
            np.testing.assert_array_equal(a[key][: 268 - 64], b[key][: 268 - 64])

    def test_margin_condition(self):
        for name in ("native_scaled", "native_centered", "fit_ABCD", "native_BCDA"):
            r = margin_check(
                self.x, self.w["native_ABCD"], self.w[name], self.p["reference"], self.p["test"]
            )
            self.assertLessEqual(r["certified"], r["match"])
            self.assertEqual(r["incorrect_certificates"], 0)

    def test_calibration_split_only(self):
        scores = self.x @ self.w["fit_ABCD"].T
        group = self.p["reference"].reshape(-1, 4)
        other = self.y.copy()
        other[self.p["test"]] = (other[self.p["test"]] + 1) % 4
        a, _ = candidate_sets(scores, self.y, group)
        b, _ = candidate_sets(scores, other, group)
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a.sum(1) > 0).all())

    def test_curve_consistency(self):
        metrics = json.loads((RESULTS / "behavior.json").read_text())
        self.assertEqual(len(metrics["trajectory"]), len(SIZES))
        for point in metrics["trajectory"]:
            for basis in ("shared", "independent"):
                actual = demo.run(basis, point["events"])["matches_selected_stream"]
                self.assertEqual(actual, point[basis])


class Artifacts(unittest.TestCase):
    def setUp(self):
        self.w = np.arange(4 * 2048, dtype="<f4").reshape(4, 2048)
        self.blob = package(self.w)
        self.man = Manifest(len(self.blob), hashlib.sha256(self.blob).hexdigest(), digest(self.w))

    def test_complete_only(self):
        self.assertEqual(verify(io.BytesIO(self.blob), self.man, 31)["state"], "match")
        for b in [
            self.blob[:-1],
            self.blob + b"x",
            b"X" + self.blob[1:],
            b"",
            self.blob[100:] + self.blob[:100],
        ]:
            verdict = verify(io.BytesIO(b), self.man)
            self.assertFalse(verdict["parsed"])
            self.assertNotEqual(verdict["state"], "match")

    def test_bounded_and_schema(self):
        for bad in [0, -1, 65537]:
            with self.assertRaises(ValueError):
                verify(io.BytesIO(self.blob), self.man, bad)
        bad = package(self.w[:1])
        self.assertEqual(
            verify(
                io.BytesIO(bad),
                Manifest(len(bad), hashlib.sha256(bad).hexdigest(), self.man.canonical),
            )["state"],
            "invalid schema",
        )

    def test_different_serializations(self):
        alt = package(self.w, "metadata")
        altman = Manifest(len(alt), hashlib.sha256(alt).hexdigest(), digest(self.w))
        self.assertNotEqual(altman.sha256, self.man.sha256)
        self.assertEqual(verify(io.BytesIO(alt), altman)["state"], "match")
        self.assertNotEqual(verify(io.BytesIO(alt), self.man)["state"], "match")

    def test_stream_chunk_boundaries(self):
        b = b"head" + bytes(range(40))
        ref = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        layout = [["head1", "BF16", [4], 4, 12], ["head2", "F32", [2, 4], 12, 44]]
        for n in (1, 2, 5, 7, 8, 12, 13, 27, 43, 44, 51):
            obj = Receiver(ref, layout)
            for j in range(0, len(b), n):
                obj.update(b[j : j + n])
            rows = obj.finish()
            self.assertEqual(rows[0]["sha256"], hashlib.sha256(b[4:12]).hexdigest())
            self.assertEqual(rows[1]["sha256"], hashlib.sha256(b[12:]).hexdigest())
            with self.assertRaises(ValueError):
                obj.finish()
            with self.assertRaises(ValueError):
                obj.update(b)
            self.assertEqual(canonical(rows[::-1]), canonical(rows))
            with self.assertRaises(ValueError):
                canonical(rows + rows)

    def test_corrupt_stream(self):
        ref = {"bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
        for s in (b"abc", b"1234", b"12345"):
            obj = Receiver(ref, [])
            with self.assertRaises(ValueError):
                obj.update(s)
                obj.finish()
        with self.assertRaises(ValueError):
            Receiver(ref, [["a", "F32", [2], 0, 4]])

    def test_full_receipts(self):
        data = json.loads((RESULTS / "receipts.json").read_text())
        models = json.loads((DATA / "releases.json").read_text())
        for k, spec in models.items():
            r = data[k]
            self.assertEqual(r["revision"], spec["revision"])
            self.assertEqual(len(r["files"]), len(spec["files"]))
            self.assertEqual(r["model_root"], canonical(r["model_records"]))
            self.assertEqual(r["model_tensors"], len(r["model_records"]))
            for f, g in zip(r["files"], spec["files"], strict=True):
                self.assertEqual(
                    (f["file"], f["size"], f["sha256"]), (g["path"], g["bytes"], g["sha256"])
                )
                self.assertEqual(f["progress"][-1], [g["bytes"], f["model_tensors"]])


if __name__ == "__main__":
    unittest.main()
