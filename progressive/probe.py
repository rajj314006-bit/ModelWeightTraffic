"""Teacher-forced scoring. These targets are measured only on loaded models."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from .prefix import sha

DATA = Path(__file__).resolve().parents[1] / "data"


def probes():
    rows = [json.loads(s) for s in (DATA / "messages.jsonl").read_text().splitlines()]
    chosen = [r for r in rows if r["split"] == "test"]
    if len(chosen) != 192 or len({r["rid"] for r in chosen}) != 192:
        raise ValueError("Unexpected probe suite")
    return chosen


def texts():
    return [r["text"] for r in probes()]


def identity(sequences):
    return sha(json.dumps(sequences, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def load(root, dtype):
    model, info = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    extras = info.get("unexpected_keys", [])
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")) or any(
        not key.endswith((".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq"))
        for key in extras
    ):
        raise ValueError(f"Unexpected load result {info}")
    return model.eval()


def tokenize(root, config, checks):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = [tokenizer.encode(text, add_special_tokens=False).ids for text in checks]
    start = config.bos_token_id
    if start is None:
        start = config.eos_token_id
    if type(start) is not int or not 0 <= start < config.vocab_size or not all(ids):
        raise ValueError("Need a valid start and nonempty examples")
    return start, ids


@torch.inference_mode()
def score(model, start, ids, batch=8):
    """Right padding occurs strictly after every scored token. No truncation."""
    loss, hits, top = [], [], []
    for i in range(0, len(ids), batch):
        seq = ids[i : i + batch]
        length = max(map(len, seq))
        inputs = torch.full((len(seq), length), start, dtype=torch.long)
        targets = torch.full_like(inputs, -1)
        for j, row in enumerate(seq):
            inputs[j, 1 : len(row)] = torch.tensor(row[:-1], dtype=torch.long)
            targets[j, : len(row)] = torch.tensor(row, dtype=torch.long)
        logits = model(input_ids=inputs, use_cache=False).logits
        mask = targets != -1
        truth = targets[mask]
        values = logits[mask]
        logloss = torch.nn.functional.cross_entropy(
            values.double(), truth, reduction="none"
        ) / math.log(2)
        pred = values.argmax(-1)
        counts = [len(row) for row in seq]
        loss.extend([v.sum().item() for v in logloss.split(counts)])
        hits.extend([v.sum().item() for v in (pred == truth).split(counts)])
        top.extend(pred.tolist())
        del logits, values
    return dict(nll_bits=loss, hits=hits, tokens=list(map(len, ids))), top


def evaluate(model, root):
    checks = texts()
    start, ids = tokenize(root, model.config, checks)
    stats, top = score(model, start, ids)
    return dict(
        probe_sha256=identity(checks),
        token_sha256=identity([start, ids]),
        start=start,
        text_bytes=sum(len(s.encode("utf-8")) for s in checks),
        **stats,
    ), top
