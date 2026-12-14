"""The general-purpose package needs only NumPy and Python's unittest."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from traffic_weights import (
    Readout,
    Receiver,
    Schema,
    compare,
    load_model,
    paired_event,
    text_features,
    text_record,
    text_schema,
)
from traffic_weights.cli import main
from traffic_weights.core import MAGIC, MAX_FRAME, canonical, parse, records
from traffic_weights.theta import PINS, REVISION, verify

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "three-events"
EXPECTED = "4603780726b4728c6c2e8952794f97bf9da10dd3f7311f7341ed12ccbc912c58"


class Lab(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.schema = Schema("desk-example-v1", 2, ["assist", "dispatch"], 1)
        self.engine = Receiver(self.schema)
        self.events = list(records(DEMO / "events.jsonl"))
        self.probes = list(records(DEMO / "probes.jsonl"))

    def cli(self, *argv, success=True):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = main(list(map(str, argv)))
        if success:
            self.assertEqual(result, 0, err.getvalue())
            return json.loads(out.getvalue())
        self.assertEqual(result, 2, out.getvalue())
        self.assertIn("error", err.getvalue())
        return None

    def compile(self, *args, folder="demo", source=None, success=True):
        return self.cli(
            "compile",
            "--schema",
            DEMO / "schema.json",
            "--events",
            source or DEMO / "events.jsonl",
            "--probes",
            DEMO / "probes.jsonl",
            "--out",
            self.path / folder,
            *args,
            success=success,
        )

    def test_schema(self):
        self.assertEqual(self.schema, Schema.from_dict(self.schema.to_dict()))
        self.assertIsInstance(self.schema.labels, tuple)
        for key, values in {
            "labels": [["a"], ["a", "a"], ["a", "a b"], "ab", list(range(257))],
            "dimension": [0, True, 4097, -1, 2.0],
            "ridge": [0, True, 1e-13, 1e13, float("nan")],
            "feature_space": ["", "--", "secret/file", 11, "a" * 97],
        }.items():
            for bad in values:
                with self.subTest(field=key, bad=bad), self.assertRaises(ValueError):
                    Schema.from_dict({**self.schema.to_dict(), key: bad})

    def test_id_join_and_immutable_state(self):
        req = dict(id="t", features=[0, 3])
        res = dict(id="t", answer="dispatch")
        pair = paired_event(req, res)
        view = self.engine.admit(pair)
        self.assertEqual(view.predict([0, 999])["label"], "dispatch")
        before = view.encode()
        self.engine.admit(self.events[0])
        self.assertEqual(view.encode(), before)
        self.assertNotEqual(view.encode(), self.engine.state.encode())
        with self.assertRaises(ValueError):
            view.weights.setflags(write=True)
        for invalid in (dict(res, id="other"), dict(res, extra=0), dict(answer="assist")):
            with self.assertRaises(ValueError):
                paired_event(req, invalid)

    def test_validation_is_atomic(self):
        item = self.events[0]
        state = self.engine.admit(item)
        bad = [
            item,
            dict(item, id="next", answer="else"),
            dict(item, id="next", surprise=2),
            dict(id="next", answer="assist"),
        ]
        bad.extend(
            dict(item, id="next", features=x)
            for x in (
                [0, 0],
                [1, np.inf],
                [1, float("nan")],
                [True, 1],
                [10**800, 1],
                [1, 2, 3],
                "X",
                [1, "1"],
                None,
            )
        )
        for invalid in bad:
            with self.assertRaises(ValueError):
                self.engine.admit(invalid)
            self.assertEqual(self.engine.count, 1)
            self.assertEqual(self.engine.state.sha256, state.sha256)
        self.engine.admit(dict(self.events[1], id="next"))
        self.assertEqual(self.engine.state.sha256, EXPECTED)

    def test_jsonl_errors(self):
        for malformed in (
            b"",
            b"[]",
            b"\x81",
            b'{"x":NaN}',
            b'{"x":1,"x":2}',
            b'{"x":{"a":1,"a":2}}',
            b"{" * (MAX_FRAME + 1),
            b"[" * 2000,
        ):
            with self.assertRaises(ValueError):
                parse(malformed)
        p = self.path / "malformed.jsonl"
        p.write_bytes(b'{"id":"r"}\n' + b" " * (MAX_FRAME + 1) + b"{}\n")
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(records(p))

    def test_batch_primal_5_classes_every_prefix(self):
        rng = np.random.default_rng(523)
        s = Schema("random-v1", 7, list("ABCDE"), 0.25)
        learner = Receiver(s)
        x, y = [], []
        for i in range(34):
            h = rng.normal(size=7)
            k = int(rng.integers(5))
            v = learner.admit(dict(id=str(i), features=h.tolist(), answer=s.labels[k]))
            x.append(h / np.linalg.norm(h))
            y.append(np.eye(5)[k] - 0.2)
            gram = np.transpose(x) @ x + 0.25 * np.eye(7)
            batch = np.linalg.solve(gram, np.transpose(x) @ y).T.astype("<f4")
            np.testing.assert_allclose(batch, v.weights, rtol=1e-6, atol=1e-7)
        self.assertEqual(learner.count, 34)

    def test_cli_hit_and_restore(self):
        report = self.compile("--target-file", DEMO / "target.json")
        self.assertEqual(report["exact_updates"], [2])
        self.assertEqual(report["states_checked"], 4)
        self.assertEqual(report["final_predictions"][0]["label"], "assist")
        folder = self.path / "demo"
        trace = list(records(folder / "trajectory.jsonl"))
        self.assertEqual([t["target_match"] for t in trace], [False, False, True, False])
        self.assertEqual(trace[2]["predictions"][0]["label"], "dispatch")
        matched = folder / "matched.twhead"
        self.assertEqual(hashlib.sha256(matched.read_bytes()).hexdigest(), EXPECTED)
        cmd = ["predict", "--model", matched, "--probes", DEMO / "probes.jsonl", "--expected"]
        self.assertEqual(self.cli(*cmd, EXPECTED)["predictions"], trace[2]["predictions"])
        self.cli(*cmd, "a" * 64, success=False)
        response = self.cli(
            "compare",
            "--left",
            matched,
            "--right",
            folder / "final.twhead",
            "--probes",
            DEMO / "probes.jsonl",
        )
        self.assertFalse(response["identical_record"])
        self.assertAlmostEqual(response["weight_cosine"], 7 / np.sqrt(50))
        self.assertEqual(response["same_choice"], 0)
        self.assertEqual(response["margin_certified"], 0)

    def test_initial_hit_missing_target_and_miss(self):
        first = self.engine.state.sha256
        self.assertEqual(self.compile("--target", first)["exact_updates"], [0])
        self.compile("--target", "", folder="bad", success=False)
        self.compile("--target", first[:10], folder="bad", success=False)
        missing = self.compile(folder="none")
        self.assertIsNone(missing["target"])
        self.assertTrue(
            all(row["target_match"] is None for row in records(self.path / "none/trajectory.jsonl"))
        )
        self.assertFalse((self.path / "none/matched.twhead").exists())
        miss = self.compile("--target", "f" * 64, folder="miss")
        self.assertEqual(miss["exact_updates"], [])
        self.assertFalse((self.path / "miss/matched.twhead").exists())

    def test_repeated_hit(self):
        # Equal counts of opposite centered labels should cancel in real arithmetic.
        engine = Receiver(Schema("one-vector", 1, ["a", "b"], 2.0))
        first = engine.state
        self.assertEqual(first.predict([1])["label"], "a")
        engine.admit(dict(id="first", features=[1], answer="a"))
        second = engine.admit(dict(id="second", features=[1], answer="b"))
        np.testing.assert_allclose(second.weights, first.weights, atol=1e-15)
        # Also produce two byte-identical nonzero snapshots by adding a
        # group whose mean equals the current fitted prediction.
        engine = Receiver(self.schema)
        initial = engine.admit(self.events[0])
        for i, label in enumerate(("assist", "assist", "dispatch", "assist")):
            final = engine.admit(dict(id=str(i), features=[1, 0], answer=label))
        self.assertEqual(initial.sha256, final.sha256)

    def test_no_partial_output_or_overwrite(self):
        for i, tail in enumerate(
            (b"{", b"{}", b"\n", b'{"id":"new-ticket","answer":"assist","features":[1,0]}')
        ):
            p = self.path / f"bad-{i}"
            p.write_bytes((DEMO / "events.jsonl").read_bytes() + tail)
            self.compile(source=p, success=False)
            self.assertFalse((self.path / "demo").exists())
        p.write_bytes(b"")
        self.compile(source=p, success=False)
        self.compile()
        book = self.path / "demo/summary.json"
        stored = book.read_bytes()
        self.compile(success=False)
        self.assertEqual(book.read_bytes(), stored)

    def test_weight_record_rejections(self):
        record = self.engine.state.encode()
        p = self.path / "m.twhead"
        n = struct.unpack_from("<I", record, len(MAGIC))[0]
        meta = len(MAGIC) + 4
        extra = MAGIC + struct.pack("<I", n + 1) + b" " + record[meta:]
        for body in (
            b"bad",
            record[:-1],
            record + b"\x00",
            extra,
            record[: meta - 4] + struct.pack("<I", 100000) + record[meta:],
            record.replace(b"fp32-v1", b"fp32-v2"),
            record[:-4] + struct.pack("<f", np.inf),
        ):
            p.write_bytes(body)
            with self.assertRaises(ValueError):
                load_model(p)
        p.write_bytes(record[:-1] + b"\x01")
        with self.assertRaisesRegex(ValueError, "digest"):
            load_model(p, self.engine.state.sha256)

    def test_bound_and_schema_binding(self):
        a = self.engine.admit(self.events[0])
        b = Readout(self.schema, a.weights * 1.01)
        c = compare(a, b, self.probes)
        self.assertEqual(c["same_choice"], c["margin_certified"])
        self.assertEqual(c["margin_certified"], 1)
        z = Receiver(self.schema).state
        self.assertIsNone(compare(a, z, self.probes)["weight_cosine"])
        self.assertEqual(compare(z, z, self.probes)["margin_certified"], 0)
        self.assertTrue(compare(a, a, self.probes)["identical_record"])
        other = Readout(Schema("another", 2, self.schema.labels, 1), a.weights)
        self.assertNotEqual(other.sha256, a.sha256)
        for args in ((a, other, self.probes), (a, b, []), (a, b, self.probes * 2)):
            with self.assertRaises(ValueError):
                compare(*args)

    def test_pins_and_descriptors(self):
        pins = json.loads((ROOT / "data/releases.json").read_text())
        self.assertEqual(pins["theta-3B"], PINS)
        with self.assertRaises(ValueError):
            verify(self.path)
        from traffic_weights.theta import tensor_name

        with self.assertRaisesRegex(ValueError, "no supported output layer"):
            tensor_name(self.schema)
        self.assertIn([4, 2048], self.cli("shapes", "--classes", 4)["layers"]["score.weight"])
        first = Schema("readout", 12, ["a", "b"], 1)
        a = Readout(first, np.ones((2, 12)))
        b = Readout(first, np.arange(24).reshape(2, 12))
        self.probes = [dict(id="test", features=[1] * 12)]
        # Small synthetic descriptor exercises layout and association only.
        z = np.array([[1] * 128, [2] * 128], dtype="float32")

        def write(p, model, block):
            meta = dict(
                revision=REVISION,
                input_sha256=model.sha256,
                tensor="classifier.weight",
                covered=24,
                schema=model.schema.to_dict(),
                shape=list(block.shape),
            )
            np.savez_compressed(
                p,
                ordered=block,
                mean=block.astype(float).mean(0),
                metadata=canonical(meta).decode(),
            )
            return p

        p = write(self.path / "a.npz", a, z)
        q = write(self.path / "b.npz", b, z[::-1])
        desc = compare(a, b, self.probes, p, q)["theta"]
        self.assertAlmostEqual(desc["mean_cosine"], 1)
        self.assertAlmostEqual(desc["ordered_cosine"], 0.8)
        with self.assertRaises(ValueError):
            compare(a, b, self.probes, q, p)
        with self.assertRaises(ValueError):
            compare(a, b, self.probes, p, None)
        q.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            compare(a, b, self.probes, p, q)

    def test_stream_hit_before_eof(self):
        # At the start of the third read, the second hit must already be
        # visible. A later malformed event makes the entire run fail.
        data = (DEMO / "events.jsonl").read_bytes().splitlines(keepends=True)
        stderr = io.StringIO()
        observed = []

        class Input:
            def __init__(source):
                source.queue = iter([data[0], data[1], b"{}\\n", b""])
                source.buffer = source

            def readline(source, limit):
                row = next(source.queue)
                if row == b"{}\\n":
                    observed.append(json.loads(stderr.getvalue()))
                return row

        with patch.object(sys, "stdin", Input()), contextlib.redirect_stderr(stderr):
            code = main(
                [
                    "compile",
                    "--events",
                    "-",
                    "--emit-hits",
                    "--schema",
                    str(DEMO / "schema.json"),
                    "--probes",
                    str(DEMO / "probes.jsonl"),
                    "--target",
                    EXPECTED,
                    "--out",
                    str(self.path / "run"),
                ]
            )
        self.assertEqual(code, 2)
        self.assertEqual(observed[0]["kind"], "prefix_hit")
        self.assertEqual(observed[0]["update"], 2)
        self.assertEqual(observed[0]["predictions"][0]["label"], "dispatch")
        self.assertFalse((self.path / "run").exists())

    def test_text_features(self):
        s = text_schema(["pay", "ship", "refund"])
        self.assertEqual(text_features(" Package: STATUS"), text_features("package status"))
        self.assertNotEqual(text_features("tracking"), text_features("returns"))
        self.assertEqual(len(text_features("Être livré", 33)), 33)
        for text in ("", " !!!! ", 2, None, "🍎" * 1025, "A" * 4097):
            with self.assertRaises(ValueError):
                text_features(text)
        row = {"id": "abc", "text": "Tracking", "answer": "ship"}
        pair = text_record(s, row)
        self.assertEqual(set(pair), {"features", "id", "answer"})
        self.assertEqual(pair["features"], text_features("Tracking"))
        with self.assertRaises(ValueError):
            text_record(self.schema, row)
        with self.assertRaises(ValueError):
            text_record(s, row, probe=True)
        with self.assertRaises(ValueError):
            text_record(s, dict(row, unnecessary="extra"))

    def test_text_cli_and_batch(self):
        text = ROOT / "examples/text-queue"
        dest = self.path / "queue"
        args = [
            "compile",
            "--events",
            text / "events.jsonl",
            "--schema",
            text / "schema.json",
            "--target-file",
            text / "target.json",
            "--probes",
            text / "probes.jsonl",
            "--out",
            dest,
        ]
        result = self.cli(*args)
        self.assertEqual(result["exact_updates"], [6])
        self.assertEqual(
            [v["label"] for v in result["final_predictions"]], ["billing", "delivery", "returns"]
        )
        restored = load_model(dest / "matched.twhead")
        records_in = list(records(text / "events.jsonl"))[:6]
        spec = restored.schema
        x = np.array([spec.vector(text_features(r["text"])) for r in records_in])
        y = np.eye(3)[[spec.labels.index(r["answer"]) for r in records_in]] - 1 / 3
        w = np.linalg.solve(x @ x.T + 0.1 * np.eye(6), y).T @ x
        np.testing.assert_allclose(w, restored.weights, atol=1e-7)
        self.assertEqual(Readout(spec, w).sha256, restored.sha256)
        out = self.cli(
            "predict", "--model", dest / "final.twhead", "--probes", text / "probes.jsonl"
        )
        self.assertEqual(out["predictions"], result["final_predictions"])
        logged = (dest / "trajectory.jsonl").read_text() + (dest / "summary.json").read_text()
        self.assertNotIn("duplicate charge", logged)
        self.assertNotIn("explain this invoice", logged)

    def test_pipe_in_subprocess(self):
        dest = self.path / "stdin"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "traffic_weights",
                "compile",
                "--schema",
                str(DEMO / "schema.json"),
                "--events",
                "-",
                "--target",
                EXPECTED,
                "--emit-hits",
                "--out",
                str(dest),
            ],
            cwd=ROOT,
            input=(DEMO / "events.jsonl").read_bytes(),
            capture_output=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(json.loads(result.stderr)["sha256"], EXPECTED)
        self.assertEqual(json.loads(result.stdout)["exact_updates"], [2])
        self.assertEqual(load_model(dest / "matched.twhead").sha256, EXPECTED)


if __name__ == "__main__":
    unittest.main()
