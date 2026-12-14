"""Model-scale framing for the reversible codec. No PyTorch required.

A publisher packs pinned, local BF16 safetensors files. No arbitrary network
parser or remote code. Receivers operate on a prefix of a trusted stage table.
All file names are labels. Only the publisher opens the specified originals.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import struct
import tempfile
from dataclasses import dataclass

import numpy as np

from . import codec
from .prefix import read_n, unique

FORMAT = "MWT-BF16-1"
CHUNK = 2**20
MAX_FILE = 8 * 1024**3
MAX_HEADER = 1024**2


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    count: int

    @property
    def matrix(self):
        return len(self.shape) == 2

    def chunks(self):
        for offset in range(0, self.count, CHUNK):
            yield offset, min(self.count - offset, CHUNK)


def header(source):
    size = read_n(source, 8)
    n = struct.unpack("<Q", size)[0]
    if not 2 <= n <= MAX_HEADER:
        raise ValueError("Invalid header length")
    raw = read_n(source, n)
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("Expected a tensor map")
    info = obj.pop("__metadata__", {})
    if not isinstance(info, dict) or not all(isinstance(v, str) for v in info.values()):
        raise ValueError("Invalid metadata")
    records = []
    for name, item in obj.items():
        if not isinstance(item, dict) or item.get("dtype") != "BF16":
            raise ValueError("Only BF16 is supported")
        dims = item.get("shape")
        if (
            not isinstance(dims, list)
            or len(dims) not in (1, 2)
            or not all(type(x) is int and 0 < x <= CHUNK for x in dims)
        ):
            raise ValueError("Invalid shape")
        length = math.prod(dims)
        if len(dims) == 2 and length % codec.BLOCK:
            raise ValueError("Only aligned matrices are supported")
        bounds = item.get("data_offsets")
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(type(k) is int for k in bounds)
            or bounds[1] - bounds[0] != 2 * length
        ):
            raise ValueError("Incorrect payload size")
        records.append((bounds[0], bounds[1], Tensor(name, tuple(dims), length)))
    end = 0
    if not records:
        raise ValueError("Missing tensors")
    for start, stop, _ in sorted(records, key=lambda x: x[0]):
        if start != end or stop + 8 + n > MAX_FILE:
            raise ValueError("Gap, overlap or oversize file")
        end = stop
    return size + raw, [entry[2] for entry in sorted(records, key=lambda x: x[0])]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@contextlib.contextmanager
def storage(in_memory=0, folder=None):
    """Four private scratch files. Optionally keep the first N stages in RAM."""
    if not 0 <= in_memory <= 4:
        raise ValueError("Invalid number of in-memory stages")
    with contextlib.ExitStack() as stack:
        yield [
            stack.enter_context(
                io.BytesIO() if i < in_memory else tempfile.TemporaryFile(dir=folder)
            )
            for i in range(4)
        ]


def publish(paths, streams):
    """Hash the originals, retain all header bytes, and write four streams."""
    if len(streams) != 4 or not paths:
        raise ValueError("Need input shards and four destinations")
    stages = [hashlib.sha256() for _ in streams]
    files = []
    names = set()
    raw_lengths = {"headers": 0, "vectors": 0, "matrices": 0}

    def send(i, data):
        streams[i].write(data)
        stages[i].update(data)

    for stream in streams:
        if stream.seek(0, 2):
            raise ValueError("Expected empty output")
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as src:
            raw, tensors = header(src)
            send(0, raw)
            digest.update(raw)
            raw_lengths["headers"] += len(raw)
            for t in tensors:
                if t.name in names:
                    raise ValueError("Repeated parameter")
                names.add(t.name)
                raw_lengths["matrices" if t.matrix else "vectors"] += 2 * t.count
                for _, count in t.chunks():
                    data = read_n(src, 2 * count)
                    digest.update(data)
                    words = np.frombuffer(data, dtype=codec.U16)
                    if t.matrix:
                        for i, p in enumerate(codec.encode(words)):
                            send(i, p)
                    else:
                        codec.finite(words)
                        send(0, data)
            if src.read(1):
                raise ValueError("Trailing bytes in input")
            files.append(dict(name=path.name, bytes=src.tell(), sha256=digest.hexdigest()))
    table = [
        dict(bits=bits, bytes=stream.tell(), sha256=h.hexdigest())
        for bits, stream, h in zip(codec.BUDGETS, streams, stages, strict=True)
    ]
    return dict(format=FORMAT, files=files, stages=table, original=raw_lengths)


def verify_stage(stream, entry):
    if stream.seek(0, 2) != entry["bytes"]:
        raise ValueError("Wrong stage size")
    stream.seek(0)
    h = hashlib.sha256()
    while data := stream.read(4 * CHUNK):
        h.update(data)
    if h.hexdigest() != entry["sha256"]:
        raise ValueError("Stage checksum mismatch")
    stream.seek(0)


def packet(streams, count):
    blocks = count // codec.BLOCK
    data = [read_n(streams[0], 34 * blocks)]
    data.extend(read_n(reader, 16 * blocks) for reader in streams[1:3])
    if len(streams) == 4:
        data.append(read_n(streams[-1], codec.tail_size(data)))
    return data


def receive(manifest, streams, sink):
    """Verify every supplied stage *before* emitting data to sink(tensor, offset, words).

    The caller must pin the manifest independently, keep sources private and
    discard output on any exception. Return the reconstructed file hashes.
    No prefix other than the complete one is expected to match the source.
    """
    if manifest["format"] != FORMAT or [s["bits"] for s in manifest["stages"]] != list(
        codec.BUDGETS
    ):
        raise ValueError("Bad manifest")
    if not 1 <= len(streams) <= 4 or not manifest["files"]:
        raise ValueError("Invalid prefix")
    for i, stream in enumerate(streams):
        verify_stage(stream, manifest["stages"][i])
    names = set()
    results = []
    for source in manifest["files"]:
        raw, tensors = header(streams[0])
        h = hashlib.sha256(raw)
        length = len(raw)
        for t in tensors:
            if t.name in names:
                raise ValueError("Duplicate parameter")
            names.add(t.name)
            length += t.count * 2
            for offset, count in t.chunks():
                if t.matrix:
                    words = codec.decode(packet(streams, count))
                else:
                    words = np.frombuffer(read_n(streams[0], 2 * count), dtype=codec.U16)
                    codec.finite(words)
                h.update(words)
                sink(t, offset, words)
        if length != source["bytes"] or (len(streams) == 4 and h.hexdigest() != source["sha256"]):
            raise ValueError("Reconstruction mismatch")
        results.append(h.hexdigest())
    if any(reader.read(1) for reader in streams):
        raise ValueError("Trailing stage data")
    return results


def costs(manifest):
    total = 0
    result = {}
    for entry in manifest["stages"]:
        total += entry["bytes"]
        result[entry["bits"]] = total
    return result
