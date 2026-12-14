"""Exact arithmetic for a restricted last-layer question, plus a counterexample.

Here x is completely known. Only a linear projection is in transit. This is
NOT an interval guarantee on an approximate Transformer or an authenticity proof.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np

from . import codec, wire
from .prefix import sha

DATA = Path(__file__).resolve().parents[1] / "data"


def integer(word):
    """Exact signed value of a finite BF16 scalar multiplied by 2**133."""
    word = int(word)
    exp = (word >> 7) & 255
    if not 0 <= word < 65536 or exp == 255:
        raise ValueError("Invalid BF16 scalar")
    mantissa = word & 127
    value = (128 + mantissa) << (exp - 1) if exp else mantissa
    return -value if word & 32768 else value


def integers(words):
    return np.frompyfunc(integer, 1, 1)(words)


def inputs():
    test = [json.loads(line) for line in (DATA / "messages.jsonl").read_text().splitlines()]
    wanted = [r["rid"] for r in test if r["split"] == "test"]
    with (
        np.load(DATA / "features.npz", allow_pickle=False) as fp,
        np.load(DATA / "teacher.npz", allow_pickle=False) as tg,
    ):
        lookup = {key: i for i, key in enumerate(fp["rid"])}
        idx = [lookup[key] for key in wanted]
        if not np.array_equal(fp["rid"], tg["rid"]):
            raise ValueError("Different probe order")
        x, w = fp["h"][idx], tg["w"]
        if x.shape != (192, 2048) or w.shape != (4, 2048):
            raise ValueError("Unexpected projection")
        h, head = codec.words32(x), codec.words32(w)
        if not np.array_equal(codec.float32(h), x) or not np.array_equal(codec.float32(head), w):
            raise ValueError("Expected exactly BF16-representable data")
        return h, head, tg["logits"][idx].argmax(1)


def block_margins(features, packets, classes=4):
    """Exact lower and upper dot-product bounds over compatible block values.

    Enforce the known maximum of each block. The best/worst point may need
    one coordinate changed to attain that maximum. Ignore file digests and
    total tail length, which can only restrict the set of completions further.
    """
    codec.finite(features)
    shaped = (classes, -1, codec.BLOCK)
    left, right = codec.bounds(packets)
    low = integers(left).reshape(shaped)
    high = integers(right).reshape(shaped)
    if low.shape[1] * codec.BLOCK != features.shape[1]:
        raise ValueError("Incompatible head")
    possible = (codec.parts(packets)[2] == 0).reshape(shaped)
    # Each feasible block has at least one candidate attaining its maximum.
    forced = np.where(low < 0, low, high)
    if len(packets) == 4:
        # Exact intervals are points; only actual maxima can be forced.
        possible = np.abs(low) == np.abs(low).max(2, keepdims=True)
    lows, highs = [], []
    for row in features:
        x = integers(row).reshape(1, -1, codec.BLOCK)
        a = x * low
        b = x * high
        minimum = np.minimum(a, b)
        maximum = np.maximum(a, b)
        fixed = x * forced
        # The sentinel is strictly larger than any 2*|BF16|^2 in integer units.
        penalty = np.where(possible, fixed - minimum, 1 << 524).min(2)
        gap = np.where(possible, maximum - fixed, 1 << 524).min(2)
        lows.append(minimum.sum(2) + penalty)
        highs.append(maximum.sum(2) - gap)
    return np.stack(lows), np.stack(highs)


def margins(features, packets, classes=4):
    lower, upper = block_margins(features, packets, classes)
    return lower.sum(2), upper.sum(2)


def decisions(lows, highs):
    if lows.shape != highs.shape or np.any(lows > highs):
        raise ValueError("Invalid intervals")
    winners = lows.argmax(1)
    safe = []
    for i, k in enumerate(winners):
        other = max(v for j, v in enumerate(highs[i]) if j != k)
        safe.append(int(k) if lows[i, k] > other else None)
    return safe


def two_models():
    """Two valid 2x64 BF16 classifiers. The last input is a constant 1."""
    layout = {"readout.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [0, 256]}}
    raw = wire.canonical(layout)
    raw += b" " * (-len(raw) % 8)
    header = struct.pack("<Q", len(raw)) + raw
    # All 128 entries but the last are zero. Last value is +1 or -1.
    return tuple(header + bytes(254) + struct.pack("<H", u) for u in (0x3F80, 0xBF80))


def counterexample():
    a, b = two_models()
    if a[:-1] != b[:-1] or a[-1] ^ b[-1] != 0x80:
        raise ValueError("Expected a one-bit difference")

    def predict(payload):
        source = io.BytesIO(payload)
        header, tensors = wire.header(source)
        if tensors[0].shape != (2, 64) or len(payload) != len(header) + 256:
            raise ValueError("Wrong example layout")
        w = integers(np.frombuffer(source.read(), dtype=codec.U16)).reshape(2, 64)
        return int(w[:, -1].argmax())

    return dict(
        file_bytes=len(a),
        shared_prefix_bytes=len(a) - 1,
        shared_sha256=sha(a[:-1]),
        digests=[sha(a), sha(b)],
        decisions=[predict(a), predict(b)],
    )


def study():
    x, w, recorded = inputs()
    ref = integers(x) @ integers(w).T
    exact = ref.argmax(1)
    packets = codec.encode(w)
    result = {}
    for n, bits in enumerate(codec.BUDGETS, 1):
        prefix = packets[:n]
        lo, hi = margins(x, prefix)
        if np.any(ref < lo) or np.any(ref > hi):
            raise ValueError("Full scores violate the bounds")
        chosen = decisions(lo, hi)
        preview = (integers(x) @ integers(codec.decode(prefix)).reshape(w.shape).T).argmax(1)
        if any(v is not None and v != exact[i] for i, v in enumerate(chosen)):
            raise ValueError("False certificate")
        result[bits] = dict(
            bytes=sum(map(len, prefix)),
            guaranteed=sum(v is not None for v in chosen),
            matches=int(np.sum(preview == exact)),
            decisions=chosen,
            preview=preview.tolist(),
        )
    return dict(
        head_bytes=w.nbytes,
        inputs=len(x),
        full=exact.tolist(),
        matches_recorded_fp32=int((exact == recorded).sum()),
        stages=result,
        counterexample=counterexample(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = study()
    print("Common-prefix counterexample", data["counterexample"])
    print(
        "Exact real arithmetic vs stored FP32", data["matches_recorded_fp32"], "/", data["inputs"]
    )
    for k, v in data["stages"].items():
        print(
            k,
            "bits",
            v["bytes"],
            "bytes",
            v["guaranteed"],
            "certified",
            v["matches"],
            "preview matches",
        )
    if args.out:
        with args.out.open("x") as handle:
            json.dump(data, handle, separators=(",", ":"))
            handle.write("\n")
