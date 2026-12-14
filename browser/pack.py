"""Pack a local byte-model state for the standalone browser reader.

The returned byte stream is the canonical bytelm-f32-v1 representation.
The release target hash is checked independently of the Python trainer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]


def canonical_bytes(state):
    payload = bytearray(b"bytelm-f32-v1\0")
    for name, array in sorted(state.items()):
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("not finite f32")
        key = name.encode("utf8")
        payload.extend(struct.pack("<I", len(key)))
        payload.extend(key)
        payload.extend(struct.pack("<I", array.ndim))
        payload.extend(struct.pack("<" + "Q" * array.ndim, *array.shape))
        payload.extend(array.astype("<f4", copy=False).tobytes(order="C"))
    return bytes(payload)


def get_states(training, results, refined=True):
    records = json.loads((results / "byte-space.json").read_text())
    if refined:
        meta = json.loads((results / "refine-trace.json").read_text())
        records["refined"] = dict(sha256=meta["sha256"])
    release = json.loads((results / "byte-release.json").read_text())["sha256"]
    for name, item in records.items():
        if name == "permuted":
            tensors = load_file(results / "byte-target.safetensors")
            ix = np.random.default_rng(913).permutation(512)
            stem = "transformer.h.0.mlp."
            for key, select in [
                ("c_fc.weight", (slice(None), ix)),
                ("c_fc.bias", ix),
                ("c_proj.weight", ix),
            ]:
                tensors[stem + key] = tensors[stem + key][select]
        elif name in {"refined", "decoded"}:
            tensors = load_file(results / f"byte-{name}.safetensors")
        else:
            tensors = load_file(training / f"{name}.safetensors")
        if len(tensors) != 16 or sum(v.size for v in tensors.values()) != 247680:
            raise ValueError("unexpected architecture")
        raw = canonical_bytes(tensors)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != item["sha256"]:
            raise ValueError("checkpoint digest mismatch")
        yield (
            name,
            dict(
                sha256=actual,
                is_target=actual == release,
                bytes=base64.b64encode(raw).decode("ascii"),
            ),
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--training", type=Path, default=ROOT / "data" / "replay")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--skip-refined", action="store_true")
    a = p.parse_args()
    with a.destination.open("x", encoding="ascii") as f:
        json.dump(
            dict(get_states(a.training, a.results, not a.skip_refined)), f, separators=(",", ":")
        )
