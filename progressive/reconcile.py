"""Investigate generation differences when the complete source is identical.

This exploratory control is selected after comparing the 704-example phase 1
run and the 192-example phase 2 run. Load the source directly with Transformers.
For each layout replay the original batches that contain any disagreement,
including their companion rows. Record lengths, row positions and logits at
the first differing token. Run only on the pinned offline 3B model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers as tr

from .probe import DATA, identity, load
from .runtime import PRIMARY, SUBJECT, sources


def prepare(tokenizer, rows):
    return [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "/system_override " + SUBJECT["prompt"]},
                {"role": "user", "content": x["text"]},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )
        for x in rows
    ]


@torch.inference_mode()
def trace(net, ids, observed):
    """Same left-padded, cached greedy rule, with two-token contrast logging."""
    pad, eos = SUBJECT["pad"], SUBJECT["eos"]
    width = max(map(len, ids))
    x = torch.full((len(ids), width), pad, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, row in enumerate(ids):
        x[i, -len(row) :] = torch.tensor(row)
        mask[i, -len(row) :] = 1
    position = (mask.cumsum(-1) - 1).clamp_min(0)
    active = torch.ones(len(ids), dtype=torch.bool)
    cache = None
    predictions = [[] for _ in ids]
    details = {}
    for step in range(SUBJECT["new_tokens_cap"]):
        out = net.model(
            input_ids=x,
            attention_mask=mask,
            position_ids=position,
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        logits = net.get_output_embeddings()(out.last_hidden_state[:, -1, :].contiguous()).float()
        if not torch.isfinite(logits[active]).all():
            raise ValueError("Nonfinite logits")
        chosen = logits.argmax(-1).masked_fill(~active, pad)
        for j in range(len(ids)):
            if active[j]:
                predictions[j].append(int(chosen[j]))
        for j, (rid, tick, a, b) in observed.items():
            if step == tick:
                row = logits[j]
                values = torch.topk(row, k=2).values
                details[rid] = dict(
                    position=j,
                    prompt_tokens=len(ids[j]),
                    padded_width=width,
                    step=step,
                    phase1_token=a,
                    phase2_token=b,
                    chosen=int(chosen[j]),
                    phase1_logit=float(row[a]),
                    phase2_logit=float(row[b]),
                    top_gap=float(values[0] - values[1]),
                )
        active &= chosen != eos
        if not active.any():
            break
        mask = torch.cat([mask, torch.ones_like(x)], dim=1)
        position = position[:, -1:] + 1
        x = chosen[:, None]
    return predictions, details


def compare(net, tokenizer, rows, targets, changes):
    ids = prepare(tokenizer, rows)
    order = sorted(range(len(rows)), key=lambda j: len(ids[j]))
    records = []
    matched = tested = 0
    step = SUBJECT["batch"]
    for start in range(0, len(ids), step):
        ix = order[start : start + step]
        tags = [rows[i]["rid"] for i in ix]
        watched = {j: (rid, *changes[rid]) for j, rid in enumerate(tags) if rid in changes}
        if not watched:
            continue
        batch = [ids[i] for i in ix]
        predictions, details = trace(net, batch, watched)
        hits = sum(targets[rid] == v for rid, v in zip(tags, predictions, strict=True))
        matched += hits
        tested += len(tags)
        records.append(
            dict(
                batch=start // step,
                inputs_sha256=identity(batch),
                observations=details,
                outputs_sha256=identity(predictions),
                matched=hits,
                rows=len(tags),
            )
        )
        print(len(rows), start, hits, len(tags), flush=True)
    return dict(
        layout=len(rows),
        input_sha256=identity(ids),
        batches=records,
        matched=matched,
        tested=tested,
    )


def run(root, records):
    folder = root / PRIMARY
    sources(folder, PRIMARY)
    torch.set_num_threads(SUBJECT["threads"])
    tokenizer = tr.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    main = [
        r
        for line in (DATA / "messages.jsonl").read_text().splitlines()
        if (r := json.loads(line))["split"] in ("train", "test")
    ]
    smaller = [r for r in main if r["split"] == "test"]
    phase1 = {
        r["rid"]: r["token_ids"] + ([SUBJECT["eos"]] if r["stopped"] else [])
        for line in (DATA / "subjects.jsonl").read_text().splitlines()
        if (r := json.loads(line))
    }
    reference = json.loads((records / PRIMARY / "progressive-16.json").read_text())
    phase2 = {r["rid"]: v for r, v in zip(smaller, reference["generated"], strict=True)}
    changes = {}
    for rid, b in phase2.items():
        a = phase1[rid]
        if a != b:
            tick = next(i for i, (s, t) in enumerate(zip(a, b, strict=False)) if s != t)
            changes[rid] = [tick, a[tick], b[tick]]
    if len(main) != 704 or len(smaller) != 192:
        raise ValueError("Different examples")
    direct = load(folder, torch.bfloat16)
    first = compare(direct, tokenizer, main, phase1, changes)
    second = compare(direct, tokenizer, smaller, phase2, changes)
    if second["input_sha256"] != reference["generation_inputs"]:
        raise ValueError("Different phase 2 inputs")
    return dict(
        source=PRIMARY, comparison_rows=192, differences=len(changes), phase1=first, phase2=second
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = run(args.models, args.records)
    with args.out.open("x") as dest:
        json.dump(result, dest, indent=2)
        dest.write("\n")
