"""A small, fully specified, causal byte transformer for the training replay.

All parameters are visible. The output projection is the input embedding
used a second time. The state dict contains no duplicates or non-weight keys.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, VOCAB, POSITIONS, HEADS = 128, 256, 128, 4
BATCH, SLOTS, SEED = 32, 96, 431
EPOCHS, STEPS, EXTRA = 8, 128, 1
CHECKS = (0, 16, 64, 112, 127, 128, 129, 144)


class Projection(nn.Module):
    """A GPT-style linear map with weight layout [input, output]."""

    def __init__(self, a, b):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(a, b))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(b))

    def forward(self, h):
        return h @ self.weight + self.bias


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = Projection(WIDTH, 3 * WIDTH)
        self.c_proj = Projection(WIDTH, WIDTH)

    def forward(self, h):
        n, t, _ = h.shape
        q, k, v = self.c_attn(h).chunk(3, dim=-1)
        q, k, v = (w.view(n, t, HEADS, WIDTH // HEADS).transpose(1, 2) for w in (q, k, v))
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.c_proj(z.transpose(1, 2).contiguous().view(n, t, WIDTH))


class Feedforward(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc = Projection(WIDTH, WIDTH * 4)
        self.c_proj = Projection(WIDTH * 4, WIDTH)

    def forward(self, h):
        return self.c_proj(F.gelu(self.c_fc(h), approximate="tanh"))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(WIDTH)
        self.attn = Attention()
        self.ln_2 = nn.LayerNorm(WIDTH)
        self.mlp = Feedforward()

    def forward(self, h):
        y = h + self.attn(self.ln_1(h))
        return y + self.mlp(self.ln_2(y))


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, WIDTH)
        self.wpe = nn.Embedding(POSITIONS, WIDTH)
        nn.init.normal_(self.wte.weight, std=0.02)
        nn.init.normal_(self.wpe.weight, std=0.02)
        self.h = nn.ModuleList([Block()])
        self.ln_f = nn.LayerNorm(WIDTH)

    def forward(self, ids):
        x = self.wte(ids) + self.wpe(torch.arange(ids.size(1)))
        return self.ln_f(self.h[0](x))


class ByteLM(nn.Module):
    def __init__(self, seed=SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.transformer = Body()

    def forward(self, ids):
        return F.linear(self.transformer(ids), self.transformer.wte.weight)


def fingerprint(state):
    """Canonical, unambiguous encoding of FP32 parameters, including shape."""
    h = hashlib.sha256(b"bytelm-f32-v1\0")
    for name in sorted(state):
        key = name.encode("utf8")
        w = state[name]
        if w.dtype != torch.float32 or not torch.isfinite(w).all():
            raise ValueError("invalid weight")
        h.update(struct.pack("<I", len(key)) + key)
        h.update(struct.pack("<I", w.ndim))
        h.update(struct.pack(f"<{w.ndim}Q", *w.shape))
        h.update(w.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C"))
    return h.hexdigest()


def batch(pairs):
    if not pairs:
        raise ValueError("no samples")
    ids = torch.zeros(len(pairs), SLOTS + 1, dtype=torch.long)
    last = torch.empty(len(pairs), dtype=torch.long)
    for j, (text, answer) in enumerate(pairs):
        data = text.encode("utf-8")
        if any(x in data for x in (0, 2, 10)) or not data or not 0 <= answer < 4:
            raise ValueError("data")
        seq = [2, *data, 10, 65 + answer]
        if len(seq) > SLOTS + 1:
            raise ValueError("length")
        ids[j, : len(seq)] = torch.tensor(seq)
        last[j] = len(data) + 1
    return ids[:, :-1], ids[:, 1:], last


class Trainer:
    def __init__(self, seed):
        self.net = ByteLM(seed)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=0.002, weight_decay=0.01, foreach=False, fused=False
        )
        self.steps = 0

    def update(self, items):
        if len(items) != BATCH:
            raise ValueError("batch size")
        x, y, end = batch(items)
        self.opt.zero_grad(set_to_none=True)
        scores = self.net(x)
        losses = F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        byte = losses[torch.arange(SLOTS)[None, :] < end[:, None]].mean()
        letter = losses[torch.arange(len(items)), end].mean()
        (byte + 2 * letter).backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=False)
        self.opt.step()
        self.steps += 1


def save_checkpoint(net, dest):
    from safetensors.torch import save_file

    save_file(net.state_dict(), str(dest))


def from_file(src: Path):
    from safetensors.torch import load_file

    net = ByteLM().eval()
    net.load_state_dict(load_file(str(src)), strict=True)
    return net


@torch.inference_mode()
def score(net, pairs):
    """Report token predictions at identical prefixes, without padding bytes."""
    letters, targets, unlocked, byte_pred, total = [], [], [], [], 0.0
    net.eval()
    for start in range(0, len(pairs), BATCH):
        ids, gold, end = batch(pairs[start : start + BATCH])
        output = net(ids)
        if not torch.isfinite(output).all():
            raise ValueError("nonfinite")
        logits = output[torch.arange(len(ids)), end]
        letters.append(logits[:, 65:69].argmax(-1).numpy())
        unlocked.append(logits.argmax(-1).numpy())
        targets.append(gold[torch.arange(len(ids)), end].numpy() - 65)
        mask = torch.arange(SLOTS)[None, :] < (end[:, None] - 1)
        total += float(F.cross_entropy(output[mask].double(), gold[mask], reduction="sum"))
        byte_pred.append(output[mask].argmax(-1).numpy())
    lab = np.concatenate(letters)
    truth = np.concatenate(targets)
    anybyte = np.concatenate(unlocked)
    b = np.concatenate(byte_pred)
    return dict(
        byte=b,
        letter=lab,
        bpb=total / (len(b) * math.log(2)),
        n_labels=len(lab),
        n_bytes=len(b),
        answered=int(((anybyte >= 65) & (anybyte <= 68)).sum()),
        matches_teacher=int((lab == truth).sum()),
        unrestricted_correct=int((anybyte == truth + 65).sum()),
    )


def settings():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def manifest(net):
    return dict(
        program="bytelm-f32-v1",
        seed=SEED,
        release_step=STEPS,
        epochs=EPOCHS,
        batch=BATCH,
        context=POSITIONS,
        training_slots=SLOTS,
        vocab=VOCAB,
        width=WIDTH,
        heads=HEADS,
        layers=1,
        matrices=len(net.state_dict()),
        parameters=sum(w.numel() for w in net.parameters()),
        torch=torch.__version__,
        sha256=fingerprint(net.state_dict()),
    )
