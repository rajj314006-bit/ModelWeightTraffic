"""Offline CPU evaluation of BF16 prefixes. No originals in the preview loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers as tr
from transformers.modeling_utils import no_init_weights

from . import codec, wire
from .assets import PINS, WEIGHTS, metadata, weights
from .probe import DATA, evaluate, identity, probes

PRIMARY = "SmolLM3-3B"
SMALL = tuple(k for k, v in PINS.items() if "checkpoints" not in v)
CASES = SMALL + (PRIMARY,)
ROUTING = json.loads((DATA / "model.json").read_text())
SUBJECT = json.loads((DATA / "subject-model.json").read_text())


def sources(root, model):
    """Verify all inputs against their pins before publishing."""
    if model == PRIMARY:
        import models

        models.check(root.parent, models=[PRIMARY])
        return [
            root / item["path"]
            for item in models.pins[PRIMARY]["files"]
            if item["path"].endswith(".safetensors")
        ]
    if model not in SMALL:
        raise ValueError("Unsupported model")
    metadata(model, root)
    weights(model, None, root)
    return [root / WEIGHTS]


def config(root):
    return tr.AutoConfig.from_pretrained(
        root / "config.json", local_files_only=True, trust_remote_code=False
    )


class Loader:
    """Allocate an architecture using its config only. Account for every parameter."""

    def __init__(self, architecture):
        with no_init_weights():
            self.net = tr.AutoModelForCausalLM.from_config(
                architecture,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
        self.net.tie_weights()
        self.net.eval()
        if self.net.get_input_embeddings().weight is not self.net.get_output_embeddings().weight:
            raise ValueError("Expected a tied output projection")
        self.dest = dict(self.net.named_parameters())
        self.offsets = {k: 0 for k in self.dest}

    def add(self, t, offset, words):
        param = self.dest[t.name]
        if (
            param.dtype != torch.bfloat16
            or tuple(param.shape) != t.shape
            or words.dtype != codec.U16
            or words.ndim != 1
            or self.offsets[t.name] != offset
            or offset + len(words) > param.numel()
        ):
            raise ValueError("Mismatch with local architecture")
        data = param.detach().view(torch.uint16).numpy().reshape(-1)
        if not param.is_contiguous():
            raise ValueError("Expected contiguous parameters")
        data[offset : offset + len(words)] = words
        self.offsets[t.name] += len(words)

    def finish(self):
        if any(self.offsets[k] != p.numel() for k, p in self.dest.items()):
            raise ValueError("Missing model parameters")
        return self.net


def preview(architecture, manifest, streams):
    loader = Loader(architecture)
    hashes = wire.receive(manifest, streams, loader.add)
    return loader.finish(), hashes


def reference(architecture, paths, kind, bits):
    """Independent baseline. Byte counts are ideals, with the same header and vectors."""
    loader = Loader(architecture)
    hashes = []
    for path in paths:
        with Path(path).open("rb") as handle:
            raw, tensors = wire.header(handle)
            digest = hashlib.sha256(raw)
            for t in tensors:
                for offset, size in t.chunks():
                    x = np.frombuffer(wire.read_n(handle, 2 * size), dtype=codec.U16)
                    if t.matrix and kind != "original":
                        x = codec.baseline(x, kind, bits)
                    loader.add(t, offset, x)
                    digest.update(x)
            hashes.append(digest.hexdigest())
    return loader.finish(), hashes


def chats(root, instruction):
    tok = tr.AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    return [
        tok.apply_chat_template(
            [
                {"role": "system", "content": "/system_override " + instruction},
                {"role": "user", "content": r["text"]},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )
        for r in probes()
    ]


@torch.inference_mode()
def routes(net, ids):
    """Replicate backbone.py's shared causal prompt and FP32 four-row projection."""
    common = 0
    for tokens in zip(*ids, strict=False):
        if len(set(tokens)) != 1:
            break
        common += 1
    if common != ROUTING["prefix_tokens"]:
        raise ValueError("Unexpected shared prompt")
    choices = net.get_output_embeddings().weight[ROUTING["answer_ids"]].float()
    pre = net.model(input_ids=torch.tensor([ids[0][:common]]), use_cache=True)
    cache = pre.past_key_values.to_legacy_cache()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    step = ROUTING["batch_size"]
    values = torch.empty((len(ids), 4), dtype=torch.float32)
    for start in range(0, len(order), step):
        group = order[start : start + step]
        tails = [torch.tensor(ids[i][common:]) for i in group]
        batch = torch.nn.utils.rnn.pad_sequence(
            tails, batch_first=True, padding_value=net.config.pad_token_id
        )
        past = tr.DynamicCache.from_legacy_cache(
            tuple(
                (k.expand(len(group), -1, -1, -1), v.expand(len(group), -1, -1, -1))
                for k, v in cache
            )
        )
        out = net.model(input_ids=batch, past_key_values=past, use_cache=True).last_hidden_state
        hidden = out[torch.arange(len(group)), [len(t) - 1 for t in tails]].float()
        values[group] = hidden @ choices.T
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite routing logits")
    return values.tolist()


@torch.inference_mode()
def greedy(net, ids, limit=12):
    """Left-padded batches, full-vocabulary greedy decisions, retaining EOS."""
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    results = [[] for _ in ids]
    pad, eos = SUBJECT["pad"], SUBJECT["eos"]
    step = SUBJECT["batch"]
    for start in range(0, len(order), step):
        group = order[start : start + step]
        width = max(len(ids[i]) for i in group)
        batch = torch.full((len(group), width), pad, dtype=torch.long)
        mask = torch.zeros_like(batch)
        for j, i in enumerate(group):
            batch[j, -len(ids[i]) :] = torch.tensor(ids[i], dtype=torch.long)
            mask[j, -len(ids[i]) :] = 1
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        cache = None
        active = torch.ones(len(group), dtype=torch.bool)
        for _ in range(limit):
            out = net.model(
                input_ids=batch,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = net.get_output_embeddings()(out.last_hidden_state[:, -1, :].contiguous())
            if not torch.isfinite(logits[active]).all():
                raise ValueError("Nonfinite generation logits")
            chosen = logits.float().argmax(-1).masked_fill(~active, pad)
            for j, i in enumerate(group):
                if active[j]:
                    results[i].append(int(chosen[j]))
            active &= chosen != eos
            if not active.any():
                break
            batch = chosen[:, None]
            pos = pos[:, -1:] + 1
            mask = torch.cat([mask, torch.ones_like(batch)], dim=1)
    return results


def assess(net, root, model, progress=lambda *args: None):
    stats, top = evaluate(net, root)
    result = dict(**stats, top=top)
    progress("teacher forcing complete")
    if model == PRIMARY:
        route_ids = chats(root, ROUTING["prompt"])
        result.update(route_inputs=identity(route_ids), logits=routes(net, route_ids))
        progress("routing complete")
        gen_ids = chats(root, SUBJECT["prompt"])
        result.update(
            generation_inputs=identity(gen_ids),
            generated=greedy(net, gen_ids, SUBJECT["new_tokens_cap"]),
        )
        progress("generation complete")
    return result
