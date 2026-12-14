"""Produce actual local, greedy full-vocabulary replies on synthetic tickets.

This optional full-model step uses only a preverified SmolLM3 snapshot.
It never contacts a remote inference provider. Batches are separable and
individual results are recorded in original message order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
import transformers as tr

from backbone import REV, encode
from evaluate import savejson
from fit import ROOT
from messages import messages

INSTRUCTION = (
    "Write a specific and concise email subject line for this customer support request. "
    "Use at most seven words in English. Return only the subject without quotation marks."
)
LIMIT = 12
BATCH = 32


def subset():
    return [r for r in messages() if r["split"] in {"train", "test"}]


@torch.inference_mode()
def greedy_tokens(net, batch, mask, pad, eos, verbose=False):
    """Unrestricted top-1 from the last position, without retaining logits."""
    active = torch.ones(len(batch), dtype=torch.bool)
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    x = batch
    cache = None
    emitted = []
    checked = 0
    for step in range(LIMIT):
        b = net.model(
            input_ids=x,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        )
        cache = b.past_key_values
        logits = net.get_output_embeddings()(b.last_hidden_state[:, -1, :].contiguous())
        assert tuple(logits.shape) == (len(batch), net.config.vocab_size)
        assert torch.isfinite(logits[active]).all()
        selected = logits.float().argmax(-1)
        assert torch.equal(selected[active], logits[active].max(-1).indices)
        checked += int(active.sum())
        ids = selected.masked_fill(~active, pad)
        emitted.append(ids)
        active &= ids != eos
        if verbose:
            print(
                "Greedy step",
                step + 1,
                "active",
                int(active.sum()),
                "peak KiB",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )
        del logits, b
        if not active.any():
            break
        x = ids[:, None]
        positions = positions[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(x)], dim=1)
    return torch.stack(emitted, dim=1), checked


@torch.inference_mode()
def generate(path: Path, out: Path, threads: int = 4):
    torch.set_num_threads(threads)
    started = time.monotonic()
    rows = subset()
    assert len(rows) == 704
    tok = tr.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    net = tr.AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).eval()
    count = sum(p.numel() for p in net.parameters())
    assert count == 3075098624
    ids = [encode(tok, r["text"], INSTRUCTION) for r in rows]
    # Contiguous groups when sorting by length avoid most left padding.
    order = sorted(range(len(rows)), key=lambda i: len(ids[i]))
    result = [None] * len(ids)
    pad = net.generation_config.pad_token_id
    eos = net.generation_config.eos_token_id
    times = []
    n_stopped = checked = 0
    partial = out.parent / ".cache" / "subject-generation"
    partial.mkdir(exist_ok=True, parents=True)
    batches = 0
    for start in range(0, len(ids), BATCH):
        ix = order[start : start + BATCH]
        stamp = time.monotonic()
        width = max(len(ids[i]) for i in ix)
        batch = torch.full((len(ix), width), pad, dtype=torch.long)
        mask = torch.zeros_like(batch)
        for a, i in enumerate(ix):
            batch[a, -len(ids[i]) :] = torch.tensor(ids[i])
            mask[a, -len(ids[i]) :] = 1
        key = hashlib.sha256(
            batch.numpy().tobytes()
            + mask.numpy().tobytes()
            + json.dumps(
                [
                    REV,
                    threads,
                    LIMIT,
                    str(torch.__version__),
                    tr.__version__,
                    eos,
                    pad,
                    "streaming-top-1-v1",
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        p = partial / (key + ".json")
        if p.exists():
            record = json.loads(p.read_text())
            assert record["key"] == key
        else:
            outputs, called = greedy_tokens(net, batch, mask, pad, eos, verbose=start == 0)
            record = dict(
                key=key,
                seconds=time.monotonic() - stamp,
                ids=outputs.tolist(),
                checked=called,
            )
            del outputs
            tmp = p.with_suffix(".partial")
            savejson(tmp, record)
            tmp.replace(p)
            batches += 1
        times.append(record["seconds"])
        checked += record["checked"]
        for i, generated in zip(ix, record["ids"], strict=True):
            assert 0 < len(generated) <= LIMIT
            hit = eos in generated
            if hit:
                n_stopped += 1
                stop = generated.index(eos)
                assert all(v == pad for v in generated[stop + 1 :])
                tokens = generated[:stop]
            else:
                assert len(generated) == LIMIT
                tokens = generated
            text = tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            result[i] = dict(rid=rows[i]["rid"], subject=text, token_ids=tokens, stopped=hit)
        print(
            f"{start + len(ix):3d}/{len(ids)}  batch {times[-1]:.2f}s  EOS so far {n_stopped}",
            flush=True,
        )
    assert all(result)
    assert checked == sum(len(v["token_ids"]) + int(v["stopped"]) for v in result)
    out.mkdir(exist_ok=True, parents=True)
    body = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in result
    ).encode()
    meta = dict(
        model="HuggingFaceTB/SmolLM3-3B",
        revision=REV,
        parameters=count,
        torch=str(torch.__version__),
        transformers=tr.__version__,
        threads=threads,
        implementation="sdpa",
        device="cpu",
        precision="bfloat16",
        batch=BATCH,
        prompt=INSTRUCTION,
        thinking=False,
        greedy=True,
        decoding="full-vocabulary argmax of the last position with KV cache",
        verified_raw_argmax=checked,
        vocabulary=net.config.vocab_size,
        eos=eos,
        pad=pad,
        new_tokens_cap=LIMIT,
        labels_restricted=False,
        examples=len(result),
        eos_count=n_stopped,
        truncated_at_limit=len(result) - n_stopped,
        sha256=hashlib.sha256(body).hexdigest(),
        times=times,
        seconds=time.monotonic() - started,
        new_batches=batches,
    )
    (out / "subjects.jsonl").write_bytes(body)
    savejson(out / "subject-model.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    generate(a.path, a.out, a.threads)
