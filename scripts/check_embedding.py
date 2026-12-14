"""Re-encode a newly formed transformer with the official local Theta-3B model.

Run by on_match.py in a separate process to isolate CPU settings, random
state and memory. A descriptor match never authorizes a native build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch
from compile_model import ROOT, load_received

sys.path.insert(0, str(ROOT))

from traffic_weights.theta import REVISION, verify


def token_digest(z):
    if z.shape != (1548, 128) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("Unexpected complete-model descriptor")
    return hashlib.sha256(z.astype("<f4", copy=False).tobytes(order="C")).hexdigest()


def comparison(task, digest, candidate):
    folder = ROOT / "results"
    stem, name = ("byte", "base_128") if task == "queue" else ("subject", "z")
    meta = json.loads((folder / f"{stem}-theta.json").read_text())
    if task == "queue":
        meta = meta[name]
    if meta["sha256"] != digest or meta["revision"] != REVISION:
        raise ValueError("Descriptor reference was made from a different release")
    with np.load(folder / f"{stem}-latents.npz", allow_pickle=False) as archive:
        reference = archive[name]
    calculated, stored = token_digest(candidate), token_digest(reference)
    a, b = (z.astype(np.float64).ravel() for z in (candidate, reference))
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den <= 0:
        raise ValueError("Empty representation")
    return dict(
        task=task,
        source_sha256=digest,
        revision=REVISION,
        shape=list(candidate.shape),
        token_sha256=calculated,
        reference_token_sha256=stored,
        identical_token_bytes=calculated == stored,
        max_abs_difference=float(np.abs(a - b).max()),
        ordered_cosine=float(np.clip(a @ b / den, -1, 1)),
    )


@torch.inference_mode()
def run(task, snapshot, folder, output):
    from byte_model import fingerprint

    net, code = load_received(task, snapshot=snapshot)
    verify(folder)
    from encode import REV, load

    if REV != REVISION:
        raise ValueError("Revision mismatch")
    pipeline = load(folder, threads=2)
    encoded = pipeline.encode(net, batch_size=1)
    if fingerprint(encoded.state_dict) != code:
        raise ValueError("Encoder input changed")
    windows = pipeline.prepare_state(encoded.state_dict)
    count = sum(int(w.mask.sum()) for w in windows)
    if len(windows) != 1 or len(encoded.latents) != 1 or count != 247680:
        raise ValueError("Incomplete weight coverage")
    active = windows[0].mask.any(-1)
    z = encoded.latents[0][active].cpu().float().numpy()
    result = comparison(task, code, z)
    result.update(covered_weights=count, windows=len(windows))
    with output.open("xb") as f:
        np.savez_compressed(f, ordered=z, metadata=json.dumps(result, allow_nan=False))
    print("Theta-3B fresh encoding", result["shape"], "cosine", result["ordered_cosine"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["queue", "subject"])
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--theta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.task, a.snapshot, a.theta, a.out)
