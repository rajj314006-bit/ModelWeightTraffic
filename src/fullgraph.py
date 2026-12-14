"""Compile the full, frozen SmolLM3 transformer for four-token decisions.

This optional stress test uses a fixed input bucket and no KV cache. It is
separate from the eager cached inference used to generate the replay data.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import argparse
import collections
import json
import time
from pathlib import Path

import torch
from torch import nn

from backbone import REV, ROOT, encode, messages, tr


class Route(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = model.model

    def forward(self, ids, last):
        # Standard causal SDPA for a right-padded batch. Padding only occurs
        # after the requested position. No sliding window in this checkpoint.
        z = self.base(
            input_ids=ids,
            attention_mask={"full_attention": None},
            use_cache=False,
            return_dict=False,
        )[0]
        h = z.gather(1, last[:, None, None].expand(-1, 1, z.shape[2]))[:, 0].float()
        # SmolLM3 ties input/output embeddings. The A/B/C/D IDs are 32:36.
        return h @ self.base.embed_tokens.weight[32:36].float().T


def batching(ids, idx, pad, width=112):
    seqs = [ids[i] for i in idx]
    if max(map(len, seqs)) > width:
        raise ValueError("prompt outside fixed bucket")
    a = torch.tensor([s + [pad] * (width - len(s)) for s in seqs])
    last = torch.tensor([len(s) - 1 for s in seqs])
    return a, last


@torch.inference_mode()
def run(path, out, threads):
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
    assert net.get_input_embeddings().weight is net.get_output_embeddings().weight
    assert [tok.encode(t, add_special_tokens=False) for t in "ABCD"] == [[i] for i in range(32, 36)]
    assert set(net.config.layer_types) == {"full_attention"}
    rows = messages()
    samples = [i for i, r in enumerate(rows) if r["split"] == "test"]
    ids = [encode(tok, r["text"]) for r in rows]
    # Four prescribed batches, one request from each class in each batch.
    groups = [[samples[j + offset] for j in [0, 48, 96, 144]] for offset in [0, 13, 26, 39]]
    args = [batching(ids, g, net.config.pad_token_id) for g in groups]
    mod = Route(net).requires_grad_(False).eval()
    print("Model loaded", time.monotonic() - start, flush=True)
    tic = time.monotonic()
    program = torch.export.export(mod, args[0], strict=True)
    elapsed = time.monotonic() - tic
    counts = collections.Counter(
        str(n.target) for n in program.graph.nodes if n.op == "call_function"
    )
    print("Exported", sum(counts.values()), "calls in", elapsed, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    # The textual graph contains symbolic parameter references. No weights.
    (out / "smollm3.aten.txt").write_text(program.graph_module.code.rstrip() + "\n")
    candidate = torch.compile(program.module(), backend="inductor", fullgraph=True, dynamic=False)
    data = []
    for g, batch in zip(groups, args, strict=True):
        tic = time.monotonic()
        eager = mod(*batch)
        t1 = time.monotonic()
        got = candidate(*batch)
        t2 = time.monotonic()
        assert torch.isfinite(got).all()
        record = dict(
            indices=g,
            eager=eager.tolist(),
            compiled=got.tolist(),
            eager_seconds=t1 - tic,
            compiled_seconds=t2 - t1,
            mismatches=int((eager.argmax(-1) != got.argmax(-1)).sum()),
            max_abs_error=float((eager - got).abs().max()),
        )
        data.append(record)
        print(
            "batch", g, "seconds", t1 - tic, t2 - t1, "mismatches", record["mismatches"], flush=True
        )
    meta = dict(
        model="HuggingFaceTB/SmolLM3-3B",
        revision=REV,
        torch=torch.__version__,
        transformers=tr.__version__,
        dtype="bfloat16, float32 projection",
        device="CPU",
        backend="Inductor",
        threads=threads,
        bucket=[4, 112],
        samples=sum(map(len, groups)),
        export_seconds=elapsed,
        compiled_first_call_includes_build=True,
        calls=sum(counts.values()),
        operator_counts=dict(counts),
        batches=data,
        mismatch_total=sum(r["mismatches"] for r in data),
        wall_seconds=time.monotonic() - start,
    )
    (out / "fullgraph.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.model, a.results, a.threads)
