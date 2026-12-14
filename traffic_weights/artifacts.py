"""Site-independent inspection of a consented, local byte stream.

No sockets, model loading or execution. A supported tensor layout does not
establish that a file is a model. A prefix match is never a verified identity.
Only an exact file size and complete SHA-256 can match an entry in a local list.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

HEADER_LIMIT = 4 * 1024**2
SAMPLE = 32768
FILE_LIMIT = 1 << 50
CATALOG_LIMIT = 4 * 1024**2
FORMAT = "mwt-local-v1"
WIDTHS = {
    "F64": 8,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U64": 8,
    "U32": 4,
    "U16": 2,
    "U8": 1,
    "BOOL": 1,
}


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def parse_header(raw):
    """Validate supported safetensors metadata and calculate total payload length."""
    if not 2 <= len(raw) <= HEADER_LIMIT or not raw.startswith(b"{"):
        raise ValueError("Unsupported header")
    table = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(table, dict):
        raise ValueError("Invalid tensor table")
    metadata = table.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError("Invalid metadata")
    if not 1 <= len(table) <= 100000:
        raise ValueError("Unexpected number of tensors")
    spans = []
    for entry in table.values():
        if not isinstance(entry, dict):
            raise ValueError("Invalid tensor")
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in WIDTHS:
            raise ValueError("Unsupported dtype")
        shape = entry.get("shape")
        bounds = entry.get("data_offsets")
        if not isinstance(shape, list) or len(shape) > 32:
            raise ValueError("Bad dimensions")
        size = WIDTHS[dtype]
        for d in shape:
            if type(d) is not int or not 0 <= d <= FILE_LIMIT:
                raise ValueError("Bad axis")
            size *= d
            if size > FILE_LIMIT:
                raise ValueError("Oversize tensor")
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(type(k) is int and 0 <= k <= FILE_LIMIT for k in bounds)
            or bounds[1] - bounds[0] != size
        ):
            raise ValueError("Bad offsets")
        spans.append(tuple(bounds))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Payload gap or overlap")
        cursor = end
    if cursor == 0 or 8 + len(raw) + cursor > FILE_LIMIT:
        raise ValueError("Invalid size")
    return len(table), cursor


@dataclass(frozen=True)
class Pin:
    label: str
    bytes: int
    sha256: str
    prefix_bytes: int
    prefix_sha256: str

    def __post_init__(self):
        if not isinstance(self.label, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.+ /@-]{0,159}", self.label
        ):
            raise ValueError("Use a short printable label")
        if (
            type(self.bytes) is not int
            or type(self.prefix_bytes) is not int
            or not 24 <= self.prefix_bytes <= min(HEADER_LIMIT + 8 + SAMPLE, self.bytes)
            or self.bytes > FILE_LIMIT
        ):
            raise ValueError("Bad byte count")
        for h in (self.sha256, self.prefix_sha256):
            if not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h):
                raise ValueError("Expected lowercase SHA-256")


class Catalog:
    """Multiple entries may share the same prefix. Never select one arbitrarily."""

    def __init__(self, pins=()):
        self.index = {}
        labels = set()
        for pin in pins:
            if pin.label in labels:
                raise ValueError("Duplicate label")
            labels.add(pin.label)
            self.index.setdefault((pin.prefix_bytes, pin.prefix_sha256), []).append(pin)

    @classmethod
    def from_bytes(cls, data, expected=None):
        if len(data) > CATALOG_LIMIT:
            raise ValueError("Catalog too large")
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Catalog hash mismatch")
        body = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
        if (
            not isinstance(body, dict)
            or body.get("format") != FORMAT
            or not isinstance(body.get("entries"), list)
            or len(body["entries"]) > 10000
        ):
            raise ValueError("Unrecognized local catalog")
        try:
            return cls(Pin(**p) for p in body["entries"])
        except TypeError as exc:
            raise ValueError("Invalid catalog entry") from exc

    @classmethod
    def bundled(cls):
        data = files("traffic_weights").joinpath("public-weights.json").read_bytes()
        return cls.from_bytes(data)


class Reader:
    def __init__(self, source, destination):
        self.source = source
        self.dest = destination
        self.n = 0
        self.h = hashlib.sha256()

    def take(self, n):
        buf = bytearray()
        while len(buf) < n:
            part = self.source.read(n - len(buf))
            if not part:
                break
            if len(part) > n - len(buf):
                raise OSError("Unexpected read size")
            self.h.update(part)
            self.n += len(part)
            if self.dest is not None and self.dest.write(part) != len(part):
                raise OSError("Incomplete destination write")
            buf.extend(part)
        return bytes(buf)

    def finish(self):
        while self.take(1 << 20):
            pass


def inspect_stream(
    source,
    catalog,
    *,
    notify=None,
    destination=None,
    available=None,
    enroll=None,
    prefix_only=False,
):
    """Inspect a forward-only stream at the application's own download boundary.

    With a destination, relay bytes unchanged regardless of the classification.
    Without it, available is an optional stable snapshot size permitting quick
    exits for unrelated or incomplete files. A callback sees early states.
    """
    if available is not None and destination is not None:
        raise ValueError("Snapshot sizes are only for read-only checks")
    reader = Reader(source, destination)
    facts = {}

    def event(status, **extra):
        return dict(status=status, bytes_checked=reader.n, **facts, **extra)

    def stop(status):
        if available is None:
            reader.finish()
        if enroll is not None:
            raise ValueError("Need a complete supported tensor file to register")
        return event(status)

    start = reader.take(8)
    if len(start) < 8:
        return stop("insufficient_data")
    if start[:4] == b"GGUF":
        version = int.from_bytes(start[4:], "little")
        if version not in (2, 3):
            return stop("unsupported")
        limits = reader.take(16)
        if len(limits) != 16:
            return stop("insufficient_data")
        tensors, pairs = struct.unpack("<QQ", limits)
        if not 1 <= tensors <= 1_000_000 or pairs > 1_000_000:
            return stop("unsupported")
        facts.update(format="gguf_header_only", tensors=tensors)
        more = SAMPLE
        expected = None
    else:
        n = int.from_bytes(start, "little")
        if not 2 <= n <= HEADER_LIMIT:
            return stop("unrecognized")
        first = reader.take(1)
        if not first:
            return stop("insufficient_data")
        if first != b"{":
            return stop("unrecognized")
        data = first + reader.take(n - 1)
        if len(data) < n:
            return stop("insufficient_data")
        try:
            tensors, payload = parse_header(data)
        except (ValueError, RecursionError, OverflowError):
            return stop("unsupported")
        expected = reader.n + payload
        facts.update(format="safetensors", tensors=tensors, expected_bytes=expected)
        more = min(SAMPLE, payload)
    if notify:
        notify(event("format_candidate"))
    if len(reader.take(more)) < more:
        return stop("incomplete" if expected else "header_only")
    n0, h0 = reader.n, reader.h.hexdigest()
    pins = catalog.index.get((n0, h0), ())
    candidates = [p for p in pins if expected is None or p.bytes == expected]
    if candidates:
        facts["candidates"] = [p.label for p in candidates]
        if notify:
            notify(event("prefix_match"))
    if available is not None and enroll is None:
        if expected and available < expected:
            return event("incomplete")
        if expected and available > expected:
            return event("length_mismatch")
        if not candidates:
            return event("unlisted")
        if all(available < p.bytes for p in candidates):
            return event("incomplete")
        if all(available > p.bytes for p in candidates):
            return event("length_mismatch")
        if prefix_only:
            return event("prefix_match")
    reader.finish()
    if expected and reader.n != expected:
        return stop("incomplete" if reader.n < expected else "length_mismatch")
    full = reader.h.hexdigest()
    if enroll is not None:
        return Pin(enroll, reader.n, full, n0, h0)
    if not candidates:
        return event("unlisted")
    matches = [p.label for p in candidates if p.bytes == reader.n and p.sha256 == full]
    if matches:
        return event("byte_match", matches=matches)
    if all(reader.n < p.bytes for p in candidates):
        return event("incomplete")
    if all(reader.n > p.bytes for p in candidates):
        return event("length_mismatch")
    return event("digest_mismatch")


def regular(info):
    return stat.S_ISREG(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def snapshot(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def inspect_file(path, catalog, *, enroll=None, prefix_only=False):
    """No following file symlinks. Suppress a definitive result if the file changes."""
    path = Path(path)
    before = path.lstat()
    if not regular(before):
        raise ValueError("Only regular local files are supported")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(os.open(path, flags), "rb", buffering=0) as source:
        opened = os.fstat(source.fileno())
        if not regular(opened) or snapshot(opened) != snapshot(before):
            raise OSError("Source changed before reading")
        result = inspect_stream(
            source, catalog, available=opened.st_size, enroll=enroll, prefix_only=prefix_only
        )
        if snapshot(os.fstat(source.fileno())) != snapshot(before) or snapshot(
            path.lstat()
        ) != snapshot(before):
            if enroll is not None:
                raise OSError("Source changed during registration")
            return dict(status="changed_during_check")
    if enroll is None:
        result["snapshot_bytes"] = opened.st_size
    return result
