"""Measure whole byte models in Theta-3B and against exact and behavioral tests.

A secondary, post-hoc symmetry check permutes hidden MLP units while keeping
their incoming and outgoing connections paired. For the decoded state, supply
only zero placeholders of the correct name, shape and dtype to the decoder.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from byte_model import (
    BATCH,
    CHECKS,
    STEPS,
    batch,
    fingerprint,
    from_file,
    save_checkpoint,
    score,
    settings,
)
from evaluate import cosine, npz, savejson
from fit import ROOT, events
from messages import messages

REF = f"base_{STEPS:03d}"
NAMES = [f"base_{n:03d}" for n in CHECKS] + [f"alternate_{STEPS:03d}", "permuted"]


@torch.no_grad()
def permute(net):
    layer = net.transformer.h[0].mlp
    ix = torch.from_numpy(np.random.default_rng(913).permutation(layer.c_fc.bias.numel()))
    layer.c_fc.weight.copy_(layer.c_fc.weight[:, ix])
    layer.c_fc.bias.copy_(layer.c_fc.bias[ix])
    layer.c_proj.weight.copy_(layer.c_proj.weight[ix, :])
    return net


def states(cache, results):
    obs = json.loads((results / "byte-observed.json").read_text())
    published = json.loads((results / "byte-release.json").read_text())
    target = from_file(results / "byte-target.safetensors")
    assert fingerprint(target.state_dict()) == published["sha256"]
    models = {}
    for name in NAMES[:-1]:
        seed, step = name.split("_")
        model = from_file(cache / f"{name}.safetensors")
        assert fingerprint(model.state_dict()) == obs[seed]["sha256"][int(step)]
        models[name] = model
    models["permuted"] = permute(from_file(results / "byte-target.safetensors"))
    return target, models


def embed(path, cache, results, threads):
    from theta.pipeline_weight_space import EncodedModel

    from encode import REV, load

    _, models = states(cache, results)
    model = load(path, threads)
    z = {}
    report = {}
    for name in dict.fromkeys([REF] + NAMES):
        net = models[name]
        d = fingerprint(net.state_dict())
        path_cache = cache / (d + ".npz")
        if not path_cache.is_file() or (
            name == REF and not (results / "byte-decoded.safetensors").is_file()
        ):
            tic = time.monotonic()
            bundle = model.encode(net, batch_size=1)
            wins = model.prepare_state(bundle.state_dict)
            valid = [w.mask.any(-1) for w in wins]
            dims = sum(int(w.mask.sum()) for w in wins)
            assert dims == sum(t.numel() for t in net.state_dict().values())
            a = torch.cat([v[m] for v, m in zip(bundle.latents, valid, strict=True)])
            assert a.shape[1] == 128 and torch.isfinite(a).all()
            tenc = time.monotonic() - tic
            tdec = 0.0
            if name == REF:
                tic = time.monotonic()
                blank = {k: torch.zeros_like(v) for k, v in bundle.state_dict.items()}
                decoded = model.decode(
                    EncodedModel(latents=bundle.latents, state_dict=blank), batch_size=1
                )
                net.load_state_dict(decoded.state_dict, strict=True)
                save_checkpoint(net, results / "byte-decoded.safetensors")
                tdec = time.monotonic() - tic
            tmp = cache / (d + ".part.npz")
            np.savez(
                tmp,
                sha256=d,
                revision=REV,
                z=a.cpu().float().numpy(),
                encode_seconds=tenc,
                decode_seconds=tdec,
                weights=dims,
                windows=len(wins),
            )
            tmp.replace(path_cache)
        record = npz(path_cache)
        assert str(record["sha256"]) == d and str(record["revision"]) == REV
        z[name] = record.pop("z")
        report[name] = {k: x.item() for k, x in record.items()}
        report[name]["shape"] = list(z[name].shape)
        print(
            name,
            z[name].shape,
            "in",
            round(report[name]["encode_seconds"], 1),
            "seconds",
            flush=True,
        )
    np.savez_compressed(results / "byte-latents.npz", **z)
    savejson(results / "byte-theta.json", report)


@torch.inference_mode()
def delta(a, b, pairs):
    err = 0.0
    for i in range(0, len(pairs), BATCH):
        x, _, end = batch(pairs[i : i + BATCH])
        mask = torch.arange(x.size(1))[None, :] <= end[:, None]
        err = max(err, float((a(x)[mask] - b(x)[mask]).abs().max()))
    return err


def flatten(net):
    return torch.cat([t.flatten() for t in net.state_dict().values()]).double().numpy()


def compare(cache, results, data, raw=False):
    settings()
    target, models = states(cache, results)
    labels = {e.feature_key: e.answer for e in events(data, "base")}
    pairs = [(r["text"], labels[r["rid"]]) for r in messages() if r["split"] == "test"]
    reference = score(target, pairs)
    release = fingerprint(target.state_dict())
    vec = flatten(target)
    if not raw:
        z = npz(results / "byte-latents.npz")
        meta = json.loads((results / "byte-theta.json").read_text())
        assert set(z) == set(models)
        models["decoded"] = from_file(results / "byte-decoded.safetensors")
    rec = {}
    answers = {}
    for k, net in models.items():
        result = score(net, pairs)
        b = result.pop("byte")
        letter_pred = result.pop("letter")
        answers[k + "_byte"] = b.astype(np.uint8)
        answers[k + "_letter"] = letter_pred.astype(np.uint8)
        t = flatten(net)
        fp = fingerprint(net.state_dict())
        result.update(
            sha256=fp,
            same=fp == release,
            raw_cosine=cosine(t, vec),
            relative_l2=np.linalg.norm(t - vec) / np.linalg.norm(vec),
            matching_bytes=(b == reference["byte"]).sum(),
            matching_letters=(letter_pred == reference["letter"]).sum(),
            max_logit_delta=delta(target, net, pairs),
        )
        if not raw and k in z:
            assert meta[k]["sha256"] == fp
            result.update(
                mean=cosine(z[k].astype(float).mean(0), z[REF].astype(float).mean(0)),
                ordered=cosine(z[k], z[REF]),
            )
        rec[k] = result
        print(
            k,
            "equal",
            result["same"],
            "bpb %.3f" % result["bpb"],
            "teacher",
            result["matches_teacher"],
            "target",
            result["matching_bytes"],
            "/",
            result["n_bytes"],
            "letters",
            result["matching_letters"],
            flush=True,
        )
    answers["target_byte"] = reference["byte"].astype(np.uint8)
    answers["target_letter"] = reference["letter"].astype(np.uint8)
    if not raw:
        savejson(results / "byte-space.json", rec)
        np.savez_compressed(results / "byte-decisions.npz", **answers)
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Local theta-3B root")
    p.add_argument("--cache", type=Path, default=ROOT / ".cache" / "bytes")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--raw", action="store_true", help="Quick console-only comparison without Theta")
    a = p.parse_args()
    if a.model:
        embed(a.model, a.cache, a.results, a.threads)
    compare(a.cache, a.results, a.data, a.raw)
