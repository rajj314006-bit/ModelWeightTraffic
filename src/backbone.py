"""Run the pinned local language model on the synthetic prompts.

We restrict next-token inference to A/B/C/D and evaluate the final projection
in float32, after a bfloat16 backbone. No service or external inference API.
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers as tr

from messages import messages

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "Classify a shop support ticket. Reply with exactly one letter. "
    "A = billing, prices, receipts or payments. "
    "B = delivery, tracking or shipping. "
    "C = technical problems, setup or troubleshooting. "
    "D = returns, exchanges or refunds. Choose the main request."
)
ALTERNATE = (
    "Classify a shop support ticket. Reply with exactly one letter. "
    "A = returns, exchanges or refunds. "
    "B = billing, prices, receipts or payments. "
    "C = delivery, tracking or shipping. "
    "D = technical problems, setup or troubleshooting. Choose the main request."
)
REV = "a07cc9a04f16550a088caea529712d1d335b0ac1"


def encode(tok, text, system=SYSTEM):
    return tok.apply_chat_template(
        [
            {"role": "system", "content": "/system_override " + system},
            {"role": "user", "content": text},
        ],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
    )


def common_prefix(ids):
    first = ids[0]
    n = 0
    for toks in zip(*ids, strict=False):
        if len(set(toks)) != 1:
            break
        n += 1
    return first[:n]


@torch.inference_mode()
def run(path, bs, out, threads, alternate=False, samples=None):
    system = ALTERNATE if alternate else SYSTEM
    if alternate:
        out = out / "alternate"
    start = time.monotonic()
    torch.set_num_threads(threads)
    tok = tr.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    net = tr.AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).eval()
    data = messages() if samples is None else samples
    ids = [encode(tok, r["text"], system) for r in data]
    pre = common_prefix(ids)
    print("prefix IDs", len(pre), "inputs", len(ids), flush=True)
    options = [tok.encode(letter, add_special_tokens=False) for letter in "ABCD"]
    assert all(len(s) == 1 for s in options)
    choice_ids = [t[0] for t in options]
    weights = net.get_output_embeddings().weight[choice_ids].float()
    assert tuple(weights.shape) == (4, 2048)
    pc = net.model(input_ids=torch.tensor([pre]), use_cache=True).past_key_values.to_legacy_cache()
    print(
        "loaded",
        sum(p.numel() for p in net.parameters()),
        "parameters",
        time.monotonic() - start,
        flush=True,
    )
    # Only the common prefix is cached. Right padding is after all selected
    # positions in the causal attention graph. Never share other ticket tokens.
    by_size = sorted(range(len(data)), key=lambda i: len(ids[i]))
    h = torch.empty(len(data), 2048)
    timings = []
    for a in range(0, len(data), bs):
        stamp = time.monotonic()
        group = by_size[a : a + bs]
        tails = [torch.tensor(ids[i][len(pre) :]) for i in group]
        x = torch.nn.utils.rnn.pad_sequence(
            tails, batch_first=True, padding_value=net.config.pad_token_id
        )
        size = len(group)
        past = tr.DynamicCache.from_legacy_cache(
            tuple((k.expand(size, -1, -1, -1), v.expand(size, -1, -1, -1)) for k, v in pc)
        )
        values = net.model(input_ids=x, past_key_values=past, use_cache=True).last_hidden_state
        h[group] = values[torch.arange(size), [len(t) - 1 for t in tails]].float()
        done = by_size[: a + bs]
        pred = (h[done] @ weights.T).argmax(1).tolist()
        truth = [data[i]["audit"] for i in done]
        correct = sum(
            t == ("DABC" if alternate else "ABCD")[p] for t, p in zip(truth, pred, strict=True)
        )
        count = sum(t is not None for t in truth)
        timings.append(time.monotonic() - stamp)
        print(
            f"{len(done)}/{len(data)} batch {timings[-1]:.2f}s audit {correct}/{count} counts {np.bincount(pred, minlength=4)}",
            flush=True,
        )
    logits = h @ weights.T
    # Check against un-cached direct passes for four categories and a mixed case.
    verify = []
    for i in [0, 129, 259, 393, 836] if samples is None else [0, len(data) // 2, len(data) - 1]:
        full = (
            net.model(input_ids=torch.tensor([ids[i]]), use_cache=False)
            .last_hidden_state[0, -1]
            .float()
        )
        direct = full @ weights.T
        verify.append(
            dict(
                index=i,
                full=int(direct.argmax()),
                cached=int(logits[i].argmax()),
                max_logit_delta=float((direct - logits[i]).abs().max()),
                cosine=float(torch.nn.functional.cosine_similarity(full, h[i], dim=0)),
            )
        )
    assert torch.isfinite(h).all() and torch.isfinite(logits).all()
    out.mkdir(exist_ok=True, parents=True)
    # Cache inputs and ground truth separately. The training compiler receives
    # features, request IDs and *only* the single hard label from HTTP.
    np.savez_compressed(out / "features.npz", h=h.numpy(), rid=np.array([r["rid"] for r in data]))
    np.savez_compressed(
        out / "teacher.npz",
        w=weights.numpy(),
        logits=logits.numpy(),
        rid=np.array([r["rid"] for r in data]),
    )
    meta = dict(
        model="HuggingFaceTB/SmolLM3-3B",
        revision=REV,
        params=sum(p.numel() for p in net.parameters()),
        prompt=system,
        prefix_tokens=len(pre),
        answer_ids=choice_ids,
        torch=torch.__version__,
        transformers=tr.__version__,
        device="CPU",
        threads=threads,
        backbone="bfloat16",
        readout="float32",
        batch_size=bs,
        examples=len(data),
        batch_seconds=timings,
        wall_seconds=time.monotonic() - start,
        full_checks=verify,
        input_sha256=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
    )
    (out / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(verify), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="SmolLM3-3B snapshot directory")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument(
        "--alternate",
        action="store_true",
        help="Rotate queue definitions in the prompt. Writes a subdirectory.",
    )
    a = p.parse_args()
    run(a.path, a.batch, a.out, a.threads, a.alternate)
