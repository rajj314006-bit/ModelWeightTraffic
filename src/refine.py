"""Reconstruct the received, known tiny model with ten latent updates.

Adapted from Weight Space Labs notebooks/refine.ipynb at c9470aa7 (MIT,
copyright 2026 WeightSpace Labs). Their objective, Adam rate and step count
are preserved. Use one window, FP32, frozen Theta-3B and optional activation
checkpointing for bounded memory. Optimize solely against the target weights.
This cannot be done from service responses alone.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from byte_model import ByteLM, fingerprint, from_file, save_checkpoint, score, settings
from byte_space import flatten
from evaluate import cosine, npz, savejson
from fit import ROOT, events
from messages import messages

STEPS = 10
RATE = 0.05


class Recompute(torch.nn.Module):
    """Discard intermediate activations during the forward phase."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, condition=None):
        from torch.utils.checkpoint import checkpoint

        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(
                self.block, x, condition, use_reentrant=True, preserve_rng_state=False
            )
        return self.block(x, condition)


def fit(path, results, threads=4, checkpoint=True):
    from theta.pipeline_weight_space import EncodedModel

    from encode import REV, load

    target = from_file(results / "byte-target.safetensors")
    target_hash = fingerprint(target.state_dict())
    assert target_hash == json.loads((results / "byte-release.json").read_text())["sha256"]
    pipe = load(path, threads)
    pipe.model.requires_grad_(False)
    pipe.model.eval()
    tic = time.monotonic()
    original = pipe.encode(target, batch_size=1)
    [w] = pipe.prepare_state(original.state_dict)
    z = torch.stack(original.latents).clone().float()
    assert z.shape == (1, 2048, 128) and int(w.mask.sum()) == 247680
    valid = w.mask.any(-1)
    logged = npz(results / "byte-latents.npz")["base_128"]
    delta = float(np.abs(logged - z[0, valid].numpy()).max())
    t0 = time.monotonic()
    print(f"encode {t0 - tic:.1f} seconds, max valid latent delta {delta:.8f}", flush=True)
    if checkpoint:
        blocks = pipe.model.autoencoder.decoder.transformer.transformer
        for i, block in enumerate(blocks):
            blocks[i] = Recompute(block)
    truth = w.tokens.float().unsqueeze(0)
    mask = w.mask.unsqueeze(0)
    pos = w.pos.unsqueeze(0)
    signals = {k: v.unsqueeze(0) for k, v in w.signals.items()}
    denominator = (truth.square() * mask).sum()
    z.requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=RATE, foreach=False)
    trace = []
    for i in range(STEPS):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        pred = pipe.model.decode(z, pos, signals=signals, batch_size=1)
        loss = ((pred - truth).square() * mask).sum() / denominator
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite reconstruction")
        loss.backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()
        optimizer.step()
        trace.append(
            dict(
                completed_before_loss=i,
                relative_squared_error=loss.item(),
                seconds=time.monotonic() - start,
            )
        )
        print(i + 1, trace[-1], flush=True)
        del pred, loss
    # A zero-valued state provides only the tensor names, shapes and dtypes.
    blank = {k: torch.zeros_like(a) for k, a in original.state_dict.items()}
    optimum = z.detach().cpu()
    new = EncodedModel(latents=list(optimum.unbind(0)), state_dict=blank)
    net = ByteLM().eval()
    net.load_state_dict(pipe.decode(new, batch_size=1).state_dict, strict=True)
    save_checkpoint(net, results / "byte-refined.safetensors")
    np.savez_compressed(
        results / "byte-refined-code.npz", padded=optimum[0].numpy(), valid=valid.numpy()
    )
    record = dict(
        revision=REV,
        target=target_hash,
        steps=STEPS,
        rate=RATE,
        trace=trace,
        threads=threads,
        latent_delta=delta,
        checkpointing=checkpoint,
        seconds=time.monotonic() - tic,
        sha256=fingerprint(net.state_dict()),
    )
    savejson(results / "refine-trace.json", record)


def compare(data=ROOT / "data", results=ROOT / "results"):
    settings()
    rows = [r for r in messages() if r["split"] == "test"]
    replies = {e.feature_key: e.answer for e in events(data, "base")}
    pairs = [(r["text"], replies[r["rid"]]) for r in rows]
    target = from_file(results / "byte-target.safetensors")
    old = from_file(results / "byte-decoded.safetensors")
    new = from_file(results / "byte-refined.safetensors")
    trace = json.loads((results / "refine-trace.json").read_text())
    assert trace["target"] == fingerprint(target.state_dict()) and trace["sha256"] == fingerprint(
        new.state_dict()
    )
    gold = score(target, pairs)
    vec = flatten(target)
    stats = {}
    pred = {}
    for k, model in [("initial", old), ("refined", new)]:
        xp = score(model, pairs)
        b = xp.pop("byte")
        ltr = xp.pop("letter")
        pred[k + "_byte"] = b.astype("uint8")
        pred[k + "_letter"] = ltr.astype("uint8")
        v = flatten(model)
        xp.update(
            raw_cosine=cosine(v, vec),
            relative_l2=np.linalg.norm(v - vec) / np.linalg.norm(vec),
            matching_bytes=(b == gold["byte"]).sum(),
            matching_letters=(ltr == gold["letter"]).sum(),
            same=fingerprint(model.state_dict()) == trace["target"],
        )
        stats[k] = xp
    np.savez_compressed(results / "refine-decisions.npz", **pred)
    print(stats)
    savejson(results / "refine.json", stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        type=Path,
        help="Local Theta-3B release folder. Omit to check stored reconstructions.",
    )
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--high-memory",
        action="store_true",
        help="Retain decoder activations during backpropagation",
    )
    a = p.parse_args()
    if a.model:
        fit(a.model, a.results, a.threads, not a.high_memory)
    compare(a.data, a.results)
