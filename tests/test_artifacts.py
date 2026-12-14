"""Offline privacy and integrity controls for the site-independent reader."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from traffic_weights.artifacts import (
    FORMAT,
    HEADER_LIMIT,
    SAMPLE,
    Catalog,
    inspect_file,
    inspect_stream,
    parse_header,
)
from traffic_weights.guard import Watch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "data" / "replay" / "base_128.safetensors"


class Fragments(io.BytesIO):
    def read(self, count=-1):
        if count < 0:
            raise AssertionError("Unbounded read")
        return super().read(min(67, count))


class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = EXAMPLE.read_bytes()
        cls.pin = inspect_file(EXAMPLE, Catalog(), enroll="fixture")
        cls.pins = Catalog([cls.pin])

    def test_split_stream_is_forwarded_and_announced_before_end(self):
        src = Fragments(self.body)
        dst = io.BytesIO()
        events = []
        result = inspect_stream(
            src,
            self.pins,
            destination=dst,
            notify=lambda e: events.append((e["status"], src.tell())),
        )
        self.assertEqual(dst.getvalue(), self.body)
        self.assertEqual(
            events,
            [
                ("format_candidate", self.pin.prefix_bytes - SAMPLE),
                ("prefix_match", self.pin.prefix_bytes),
            ],
        )
        self.assertEqual(result["matches"], ["fixture"])
        self.assertLess(events[1][1], len(self.body))

    def test_still_relay_unrecognized_or_damaged_inputs(self):
        for payload in [
            b"",
            b"a private unrelated download",
            os.urandom(4097),
            self.body[:-1],
            self.body + b"!",
            self.body[:-1] + bytes([self.body[-1] ^ 1]),
        ]:
            out = io.BytesIO()
            result = inspect_stream(io.BytesIO(payload), self.pins, destination=out)
            self.assertEqual(out.getvalue(), payload)
            self.assertNotIn("matches", result)
            self.assertNotIn("private", str(result))

    def test_same_prefix_last_bit_changed(self):
        altered = self.body[:-1] + bytes([self.body[-1] ^ 1])
        record = inspect_stream(io.BytesIO(altered), self.pins)
        self.assertEqual(record["candidates"], ["fixture"])
        self.assertEqual(record["status"], "digest_mismatch")
        again = inspect_stream(
            io.BytesIO(self.body),
            Catalog(
                [
                    self.pin,
                    replace(self.pin, label="sibling", sha256=hashlib.sha256(altered).hexdigest()),
                ]
            ),
        )
        self.assertEqual(again["candidates"], ["fixture", "sibling"])
        self.assertEqual(again["matches"], ["fixture"])

    def test_header_bounds(self):
        field = dict(dtype="F32", shape=[5], data_offsets=[0, 20])
        self.assertEqual(parse_header(json.dumps({"x": field}).encode()), (1, 20))
        for obj in [
            {"a": field, "b": field},
            {"a": dict(field, dtype="X")},
            {"x": dict(field, shape=[True])},
            {"x": dict(field, shape=[-1])},
            {"x": dict(field, data_offsets=[4, 24])},
            {"__metadata__": {}},
            {"x": dict(field, shape=[1 << 40, 1 << 40])},
        ]:
            with self.assertRaises(ValueError):
                parse_header(json.dumps(obj).encode())
        with self.assertRaises(ValueError):
            parse_header(b'{"x":{}, "x":{}}')
        for raw in [
            b"\x80\x04",
            struct.pack("<Q", HEADER_LIMIT + 1),
            b"Z" * 80,
            b"GGUF" + bytes(500),
        ]:
            self.assertNotIn("format", inspect_stream(io.BytesIO(raw), self.pins))

    def test_no_inspection_beyond_prefix_for_unlisted_local_file(self):
        stream = io.BytesIO(self.body)
        r = inspect_stream(stream, Catalog(), available=len(self.body))
        self.assertEqual(r["status"], "unlisted")
        self.assertEqual(stream.tell(), self.pin.prefix_bytes)
        src = io.BytesIO(os.urandom(1 << 15))
        inspect_stream(src, self.pins, available=32768)
        self.assertLessEqual(src.tell(), 9)

    def test_gguf_is_only_a_header_indication(self):
        header = struct.pack("<4sIQQ", b"GGUF", 3, 120, 7)
        r = inspect_stream(Fragments(header + bytes(200)), self.pins)
        self.assertEqual((r["format"], r["status"]), ("gguf_header_only", "header_only"))
        self.assertNotIn("format", inspect_stream(io.BytesIO(header[:8] + bytes(32)), self.pins))

    def test_catalog_is_pinned_strict_and_local(self):
        body = json.dumps(dict(format=FORMAT, entries=[vars(self.pin)])).encode()
        c = Catalog.from_bytes(body, hashlib.sha256(body).hexdigest())
        self.assertEqual(c.index, self.pins.index)
        with self.assertRaises(ValueError):
            Catalog.from_bytes(body, "0" * 64)
        with self.assertRaises(ValueError):
            Catalog([self.pin, self.pin])
        with self.assertRaises(ValueError):
            replace(self.pin, label="http://send.example")
        with self.assertRaises(ValueError):
            Catalog.from_bytes(b'{"format":"a","format":"b"}')

    def test_directory_opt_in_no_filesystem_actions(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            existing = folder / "existing"
            existing.write_bytes(self.body)
            m = Watch(folder, self.pins)
            self.assertFalse(m.poll())
            (folder / "other").write_bytes(b"personal data")
            (folder / "subdir").mkdir()
            (folder / "subdir" / "untouched").write_bytes(self.body)
            new = folder / "sensitive-name.mp4.crdownload"
            new.write_bytes(self.body[: self.pin.prefix_bytes])
            events = m.poll()
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["status"], "incomplete")
            self.assertNotIn("sensitive", str(events))
            with new.open("ab") as dest:
                dest.write(self.body[self.pin.prefix_bytes :])
            self.assertEqual(m.poll()[0]["status"], "prefix_match")
            self.assertEqual(m.poll()[0]["status"], "byte_match")
            self.assertFalse(m.poll())
            self.assertEqual(new.read_bytes(), self.body)
            self.assertEqual((folder / "other").read_bytes(), b"personal data")
            self.assertEqual(existing.read_bytes(), self.body)
            self.assertEqual(events[0]["item"], 1)
            new.write_bytes(b"replacement")
            self.assertEqual(m.poll(), [{"item": 1, "status": "previous_match_invalidated"}])
            self.assertFalse(m.poll())

    @unittest.skipUnless(os.name == "posix", "POSIX-specific path types")
    def test_links_and_pipes_are_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            sample = folder / "first"
            sample.write_bytes(self.body)
            m = Watch(folder, self.pins)
            os.link(sample, folder / "second")
            symlink = folder / "link"
            symlink.symlink_to(EXAMPLE)
            os.mkfifo(folder / "pipe")
            self.assertEqual(m.poll(), [])
            with self.assertRaises(ValueError):
                inspect_file(symlink, self.pins)
            with self.assertRaises(ValueError):
                inspect_file(folder / "pipe", self.pins)

    def test_concurrent_replacement_discards_result(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "item"
            path.write_bytes(self.body)

            def update(*args, **kwargs):
                result = inspect_stream(*args, **kwargs)
                with path.open("ab") as output:
                    output.write(b"x")
                return result

            with patch("traffic_weights.artifacts.inspect_stream", side_effect=update):
                result = inspect_file(path, self.pins)
            self.assertEqual(result, {"status": "changed_during_check"})

    def test_cli_passive_and_enforced_are_different(self):
        args = [sys.executable, "-m", "traffic_weights.guard"]
        first = subprocess.run(
            [*args, "check", str(EXAMPLE), "--require-match"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        self.assertEqual(json.loads(first.stdout)["status"], "byte_match")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "local"
            call = [*args, "stream", "--require-match", "--save-new", str(out)]
            r = subprocess.run(call, input=b"other", cwd=ROOT, capture_output=True)
            self.assertEqual(r.returncode, 3)
            self.assertEqual(out.read_bytes(), b"other")
            r = subprocess.run(call, input=self.body, cwd=ROOT, capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(out.read_bytes(), b"other")
            self.assertNotIn(str(out).encode(), r.stderr)
