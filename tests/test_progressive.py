"""Small, offline tests of prefix isolation, exact precision and error bounds."""

from __future__ import annotations

import copy
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from progressive import certify, codec, estimate, prefix, wire
from progressive.assets import PINS, panel_cases

ROOT = Path(__file__).resolve().parents[1]


def safe(table, data):
    raw = wire.canonical(table)
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(5).normal(size=(2048, 32)).astype("<f4")
        self.key = "embed_out.weight"
        self.head = {self.key: dict(shape=[2048, 32], dtype="F32", data_offsets=[0, self.w.nbytes])}
        self.body = safe(self.head, self.w.tobytes())

    def test_reads_end_at_budget_and_ignore_any_suffix(self):
        stream = io.BytesIO(self.body)
        seen = prefix.read_prefixes(stream)
        for n in prefix.BUDGETS:
            point = next(seen)
            self.assertEqual(point["rows"], n)
            self.assertEqual(point["bytes"], stream.tell())
            self.assertEqual(len(point["features"]), 16)
            sliced = self.body[: point["bytes"]]
            self.assertEqual(prefix.observe(sliced, n), point)
            self.assertEqual(prefix.observe(sliced + b"unrelated tail", n), point)
            with self.assertRaises(ValueError):
                prefix.observe(sliced[:-1], n)

    def test_fail_closed_on_bad_or_unsupported_first_tensor(self):
        for case in [
            b"",
            struct.pack("<Q", 2**32),
            safe({}, b""),
            safe({"other": self.head[self.key]}, self.w.tobytes()),
            safe(self.head, bytes(self.w.nbytes)),
        ]:
            with self.assertRaises(ValueError):
                prefix.observe(case)
        for field, value in (("dtype", "U8"), ("shape", [2048, False]), ("data_offsets", [0, 20])):
            header = copy.deepcopy(self.head)
            header[self.key][field] = value
            with self.assertRaises(ValueError):
                prefix.observe(safe(header, self.w.tobytes()))

    def test_estimator_uses_only_numeric_inputs(self):
        x = np.linspace(-2, 2, 48).reshape(24, 2)
        y = np.column_stack((x[:, 0] ** 2, x[:, 1] * 0.2))
        a = estimate.neural(x, y, x[:6])
        b = estimate.neural(x, y, x[:6])
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(np.abs(a - y[:6]).mean(), np.abs(y.mean(0) - y[:6]).mean())

    def test_split_excludes_whole_sizes_and_steps(self):
        cases = list(panel_cases())
        self.assertEqual(len(cases), 99)
        digests = [
            PINS[k]["checkpoints"][str(s)]["sha256"] if s is not None else PINS[k]["sha256"]
            for k, s in cases
        ]
        self.assertEqual(len(set(digests)), 99)
        groups = np.array([x[0] for x in cases[:96]])
        steps = np.array([x[1] for x in cases[:96]])
        grid = np.searchsorted(np.unique(steps), steps)
        for name in ("cross", "within"):
            count = np.zeros(len(groups), int)
            for a, b in estimate.masks(name, groups, grid):
                self.assertFalse(set(steps[a]) & set(steps[b]))
                self.assertEqual(bool(set(groups[a]) & set(groups[b])), name == "within")
                self.assertEqual((a.sum(), b.sum()), (36 if name == "cross" else 12, 12))
                count[b] += 1
            self.assertTrue((count == 1).all())


class CodecTests(unittest.TestCase):
    def roundtrip(self, x):
        packets = codec.encode(x)
        self.assertEqual(codec.tail_size(packets[:3]), len(packets[-1]))
        for i in range(1, 5):
            view = packets[:i]
            y = codec.decode(view)
            low, high = map(codec.float32, codec.bounds(view))
            for v in (codec.float32(x), codec.float32(y)):
                self.assertTrue(np.all((low <= v) & (v <= high)))
        self.assertTrue(np.array_equal(x, y))
        self.assertEqual(codec.encode(y), packets)

    def test_every_finite_word_including_signed_zero(self):
        x = np.arange(65536, dtype=codec.U16)
        x[(x & 32767) > codec.MAX_FINITE] = 0
        self.roundtrip(x)
        np.random.default_rng(40).shuffle(x)
        self.roundtrip(x)
        np.testing.assert_array_equal(x, codec.words32(codec.float32(x)))

    def test_escapes_boundary_and_degenerate_blocks(self):
        m = 16256
        r = [0, 1, 3, 4, 254, 255, 256, 257, 758, 759, 760, 761, m, m - 1, 5000, 2000]
        self.roundtrip(np.array([m - i for i in r] * 4, dtype=codec.U16))
        self.roundtrip(np.zeros(64, dtype=codec.U16))
        self.roundtrip(np.full(64, 32768, dtype=codec.U16))
        bad = np.full(64, 0x7F80, dtype=codec.U16)
        with self.assertRaises(ValueError):
            codec.encode(bad)
        with self.assertRaises(ValueError):
            codec.encode(np.zeros(63, dtype=codec.U16))

    def test_syntax_and_canonical_checks(self):
        p = codec.encode(np.full(64, 0x3F80, dtype=codec.U16))
        for pieces in [
            (),
            (p[0][:-1],),
            p + (b"",),
            p[:3] + (p[3][:-1],),
            p[:3] + (b"\xff" * 24,),
            (b"\xff\xff" + p[0][2:],),
        ]:
            with self.assertRaises(ValueError):
                codec.decode(pieces)

    def test_exact_classifier_intervals_cover_signed_inputs(self):
        rng = np.random.default_rng(313)
        h = codec.words32(rng.normal(size=(7, 64)))
        w = codec.words32(rng.normal(size=(4, 64)))
        packets = codec.encode(w)
        truth = certify.integers(h) @ certify.integers(w).T
        prev = None
        for i in range(1, 5):
            low, high = certify.margins(h, packets[:i])
            self.assertTrue(np.all((low <= truth) & (truth <= high)))
            if prev is not None:
                self.assertTrue(np.all((prev[0] <= low) & (high <= prev[1])))
            for k, v in enumerate(certify.decisions(low, high)):
                if v is not None:
                    self.assertEqual(v, truth[k].argmax())
            prev = low, high
        np.testing.assert_array_equal(low, truth)
        np.testing.assert_array_equal(high, truth)
        self.assertEqual(certify.decisions(np.array([[1, 1]]), np.array([[1, 1]])), [None])

    def test_exact_bf16_scaling(self):
        for w, x in [(1, 1), (0x8000, 0), (0x3F80, 1 << 133), (0xBF80, -(1 << 133)), (0x80, 128)]:
            self.assertEqual(certify.integer(w), x)
        proof = certify.counterexample()
        self.assertEqual(proof["decisions"], [1, 0])
        self.assertEqual(proof["shared_prefix_bytes"] + 1, proof["file_bytes"])


class PacketTests(unittest.TestCase):
    def test_whole_file_including_headers_raw_vectors_and_exact_digest(self):
        w = codec.words32(np.random.default_rng(8).normal(size=128))
        vec = np.array([0, 1, 32768], dtype=codec.U16)
        data = safe(
            {
                "w": {"shape": [2, 64], "data_offsets": [0, 256], "dtype": "BF16"},
                "v": {"shape": [3], "data_offsets": [256, 262], "dtype": "BF16"},
            },
            w.tobytes() + vec.tobytes(),
        )
        with tempfile.TemporaryDirectory() as root, wire.storage(2) as streams:
            p = Path(root) / "a"
            p.write_bytes(data)
            manifest = wire.publish([p], streams)
            for n in range(1, 5):
                words = {}

                def receive(t, _, a, words=words):
                    words[t.name] = a

                hashes = wire.receive(manifest, streams[:n], receive)
                self.assertEqual(words["v"].tobytes(), vec.tobytes())
                if n == 4:
                    self.assertEqual(words["w"].tobytes(), w.tobytes())
                    self.assertEqual(hashes, [prefix.sha(data)])
            for i in range(4):
                stream = streams[i]
                stream.seek(0)
                body = stream.read()
                broken = streams.copy()
                broken[i] = io.BytesIO(bytes([body[0] ^ 1]) + body[1:])
                with self.assertRaisesRegex(ValueError, "checksum"):
                    wire.receive(
                        manifest, broken, lambda *args: self.fail("Invalid stream consumed")
                    )
            with self.assertRaises(ValueError):
                wire.receive(manifest, [streams[0], streams[2]], lambda *args: None)

    def test_real_small_blob_pair_valid_in_reference_parser(self):
        try:
            from safetensors import safe_open
        except ImportError:
            self.skipTest("Optional safetensors package")
        with tempfile.TemporaryDirectory() as root:
            for file in certify.two_models():
                path = Path(root) / "pair"
                path.write_bytes(file)
                with safe_open(path, framework="numpy") as f:
                    self.assertEqual(f.get_slice("readout.weight").get_shape(), [2, 64])

    def test_control_record(self):
        evidence = ROOT / "progressive" / "evidence" / "projection.json"
        supplied = json.loads(evidence.read_text())
        self.assertEqual(supplied["counterexample"], certify.counterexample())
        for stage in supplied["stages"].values():
            self.assertEqual(len(stage["decisions"]), 192)
            self.assertEqual(stage["guaranteed"], sum(k is not None for k in stage["decisions"]))
            self.assertTrue(
                all(
                    v is None or v == ref
                    for v, ref in zip(stage["decisions"], supplied["full"], strict=True)
                )
            )
