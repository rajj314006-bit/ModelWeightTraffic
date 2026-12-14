"""A second, independent feature extractor for approved request text."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from evaluate import savejson
from fit import ROOT
from messages import messages

REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TAG = "Qwen3-Embedding-0.6B"
INSTRUCTION = "Identify the principal issue in this e-commerce support ticket for assignment to a service team."


@torch.inference_mode()
def encode(path, out=ROOT / "data", samples=None, threads=2):
    examples = messages() if samples is None else samples
    torch.set_num_threads(threads)
    tic = time.monotonic()
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    net = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    h = []
    for start in range(0, len(examples), 32):
        text = [f"Instruct: {INSTRUCTION}\nQuery:{r['text']}" for r in examples[start : start + 32]]
        batch = tok(text, padding=True, return_tensors="pt")
        if not batch.attention_mask[:, -1].all() or batch.input_ids.shape[1] > 512:
            raise ValueError("invalid input")
        last = net(**batch, use_cache=False).last_hidden_state[:, -1, :].float()
        h.append(torch.nn.functional.normalize(last, dim=-1).cpu().numpy())
        if start % 128 == 0:
            print(
                start + len(text), "/", len(examples), round(time.monotonic() - tic, 2), flush=True
            )
    vec = np.concatenate(h)
    assert vec.shape == (len(examples), 1024) and np.isfinite(vec).all()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "qwen.npz", rid=[r["rid"] for r in examples], x=vec)
    rec = dict(
        model="Qwen/" + TAG,
        revision=REV,
        instruction=INSTRUCTION,
        shape=vec.shape,
        dtype="bfloat16",
        batch=32,
        threads=threads,
        seconds=time.monotonic() - tic,
        parameters=sum(p.numel() for p in net.parameters()),
    )
    savejson(out / "qwen.json", rec)
    return vec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "data")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    encode(a.path, a.output, threads=a.threads)
