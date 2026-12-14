"""Encode real weight snapshots using the released Theta-3B pipeline, on CPU.

A single 4 x 2048 readout has 32 valid tokens. Preserve token order, mask
padding only for analysis and use the official padded window for inference.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from theta import ThetaConfig, WeightSpacePipeline

from fit import POLICIES, ROOT, SIZES, digest

REV = "c77103ee498173e4edc96278fc4fcf2957be4cb4"
DECODE = {
    "native_ABCD",
    "fit_ABCD",
    "ref_ABCD",
    "native_shifted",
    "native_BCDA",
    "fit_BCDA",
    "s0_512_null",
}


class Head(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.score = torch.nn.Linear(2048, 4, bias=False)
        with torch.no_grad():
            self.score.weight.copy_(torch.from_numpy(w))

    def forward(self, h):
        return self.score(h)


def load(path, threads):
    torch.set_num_threads(threads)
    # transformers 4.57 constructs a dummy default config just to log it.
    # ThetaConfig requires d_model and num_layers. Mark that correctly.
    ThetaConfig.has_no_defaults_at_init = True
    pipe = WeightSpacePipeline.from_pretrained(path, local_files_only=True, use_amp=False)
    pipe.model.eval()
    assert sum(p.numel() for p in pipe.model.parameters()) == 3267324544
    assert next(pipe.model.parameters()).dtype == torch.float32
    return pipe


@torch.inference_mode()
def encode(pipe, w, decode=False, *, blank_template=False):
    m = Head(w).eval()
    t0 = time.monotonic()
    out = pipe.encode(m, batch_size=1)
    win = pipe.prepare_state(out.state_dict)
    assert len(win) == 1 and len(out.latents) == 1
    mask = win[0].mask.any(-1)
    z = out.latents[0][mask].float().cpu()
    assert z.shape == (32, 128) and win[0].mask.sum() == 8192 and torch.isfinite(z).all()
    assert torch.equal(win[0].tokens[mask].flatten(), m.score.weight.flatten())
    t1 = time.monotonic()
    bundle = {"z": z.numpy(), "encode_s": t1 - t0, "digest": digest(w), "revision": REV}
    if decode:
        if blank_template:
            from theta.pipeline_weight_space import EncodedModel

            blank = {name: torch.zeros_like(value) for name, value in out.state_dict.items()}
            out = EncodedModel(latents=out.latents, state_dict=blank)
        back = pipe.decode(out, batch_size=1).state_dict["score.weight"].float().cpu()
        assert torch.isfinite(back).all()
        bundle.update(decoded=back.numpy(), decode_s=time.monotonic() - t1)
    return bundle


def priority(keys):
    seq = [
        "native_ABCD",
        "fit_ABCD",
        "ref_ABCD",
        "native_BCDA",
        "fit_BCDA",
        "ref_BCDA",
        "native_shifted",
        "native_centered",
        "native_scaled",
        "s0_512_null",
        "random",
        "native_BACD",
        "ref_BACD",
        "fit_BACD",
    ]
    seq.extend(f"s0_{n}_{p}" for n in SIZES for p in ("ABCD", "BCDA", "null", "BACD"))
    seq.extend(f"{a}_{p}" for a in ("ref", "fit", "native") for p in POLICIES)
    seq.extend(k for k in keys if k.startswith("change_"))
    seq.extend(keys)
    return [s for s in dict.fromkeys(seq) if s in keys]


def run(path, results, cache, threads, limit):
    index = json.loads((results / "digests.json").read_text())
    cache.mkdir(exist_ok=True, parents=True)
    pipe = None
    seen = set()
    count = 0
    todo = priority(list(index))
    need_decode = {index[k] for k in DECODE if k in index}
    with np.load(results / "heads.npz", allow_pickle=False) as archive:
        for k in todo:
            h = index[k]
            if h in seen:
                continue
            seen.add(h)
            dest = cache / (h + ".npz")
            w = archive[k]
            assert h == digest(w)
            if dest.exists():
                with np.load(dest, allow_pickle=False) as z:
                    if (
                        str(z["digest"]) == h
                        and str(z["revision"]) == REV
                        and (h not in need_decode or "decoded" in z)
                    ):
                        continue
            if pipe is None:
                pipe = load(path, threads)
                print("Theta-3B loaded. Using", threads, "CPU threads", flush=True)
            result = encode(pipe, w, h in need_decode)
            tmp = cache / (h + ".part.npz")
            np.savez(tmp, **result)
            tmp.replace(dest)
            count += 1
            print(
                len(seen),
                len(set(index.values())),
                k,
                "encode",
                round(result["encode_s"], 2),
                "decode",
                round(result.get("decode_s", 0), 2),
                "z rms",
                round(float(np.sqrt(np.mean(result["z"] ** 2))), 4),
                flush=True,
            )
            if limit and count >= limit:
                break
    collect(results, cache, index, threads)


def collect(results, cache, index, threads):
    zs = {}
    decoded = {}
    stats = {}
    aliases = {}
    for name, h in index.items():
        filename = cache / (h + ".npz")
        if not filename.exists():
            continue
        with np.load(filename, allow_pickle=False) as obj:
            assert str(obj["digest"]) == h and str(obj["revision"]) == REV
            if h not in stats:
                stats[h] = dict(encode=float(obj["encode_s"]), decode=float(obj.get("decode_s", 0)))
                aliases[h] = name
            zs[name] = obj["z"]
            if "decoded" in obj:
                decoded[name] = obj["decoded"]
    np.savez_compressed(results / "latents.npz", **zs)
    np.savez_compressed(results / "decoded.npz", **decoded)
    meta = dict(
        model="weightspacelabs/theta-3B",
        revision=REV,
        parameters=3267324544,
        wsl_theta=version("wsl-theta"),
        torch=torch.__version__,
        dtype="float32",
        threads=threads,
        device="CPU",
        key="score.weight",
        shape=[4, 2048],
        valid=32,
        padded_to=2048,
        using="posterior mean",
        latents=[32, 128],
        unique=len(stats),
        checkpoints=len(zs),
        complete=len(zs) == len(index),
        seconds=stats,
    )
    (results / "theta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        len(zs),
        "names and",
        len(stats),
        "distinct real Theta encodings. Complete:",
        meta["complete"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "encodings")
    parser.add_argument(
        "--limit", type=int, default=0, help="0 for all. Other values yield partial archives."
    )
    parser.add_argument("--collect-only", action="store_true")
    a = parser.parse_args()
    if a.collect_only:
        collect(a.results, a.cache, json.loads((a.results / "digests.json").read_text()), a.threads)
    else:
        run(a.model, a.results, a.cache, a.threads, a.limit)
