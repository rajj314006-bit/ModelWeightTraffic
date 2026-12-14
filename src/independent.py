"""Independent sentence embeddings. Receives synthetic ticket text alone."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from messages import messages

ROOT = Path(__file__).resolve().parents[1]
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@torch.inference_mode()
def encode(path, out=ROOT / "data", samples=None):
    rows = messages() if samples is None else samples
    torch.set_num_threads(1)
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    features = []
    for i in range(0, len(rows), 32):
        tokens = tok(
            [r["text"] for r in rows[i : i + 32]],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        states = model(**tokens).last_hidden_state
        mask = tokens.attention_mask[..., None].float()
        means = (states * mask).sum(1) / mask.sum(1)
        features.append(torch.nn.functional.normalize(means, p=2, dim=1))
    x = torch.cat(features)
    assert x.shape == (len(rows), 384) and torch.isfinite(x).all()
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "independent.npz", x=x.numpy(), rid=np.array([r["rid"] for r in rows])
    )
    meta = dict(
        model="sentence-transformers/all-MiniLM-L6-v2",
        revision=REV,
        pooling="masked mean and L2",
        rows=len(rows),
        shape=list(x.shape),
        wall_seconds=time.monotonic() - start,
    )
    (out / "independent.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "data")
    a = p.parse_args()
    encode(a.model, a.out)
