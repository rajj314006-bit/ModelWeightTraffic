"""Cooperative load measurement and live, gated inference.

This demonstration runs on ONE trusted computer. Measurements are local
self-reports. It offers no hardware attestation and no remote proof.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from messages import messages
from release import ROOT, canonical
from traffic import LABELS, replay


def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def trust(folder, tag, results):
    pins = json.loads((ROOT / "data/releases.json").read_text())[tag]
    rec = json.loads((results / "receipts.json").read_text())[tag]
    if pins["revision"] != rec["revision"] or len(pins["files"]) != len(rec["files"]):
        raise ValueError("revision")
    for pin, item in zip(pins["files"], rec["files"], strict=True):
        p = folder / pin["path"]
        if (
            item["file"] != pin["path"]
            or item["size"] != pin["bytes"]
            or item["sha256"] != pin["sha256"]
            or p.stat().st_size != pin["bytes"]
            or file_sha(p) != pin["sha256"]
        ):
            raise ValueError("file mismatch")
    if canonical(rec["model_records"]) != rec["model_root"]:
        raise ValueError("manifest")
    return rec


def live_root(module, rec):
    state = module.state_dict()
    wanted = {q["name"] for q in rec["model_records"]}
    extras = set(state) - wanted
    # The HF serialization saves tied input/output embeddings once.
    if extras == {"lm_head.weight"}:
        if state["lm_head.weight"].data_ptr() != state["model.embed_tokens.weight"].data_ptr():
            raise ValueError("untied output")
    elif extras:
        raise ValueError("unexpected tensor keys")
    rows = []
    for key in sorted(wanted):
        t = state[key].detach()
        if t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError("CPU contiguous tensors only")
        kind = {
            torch.float32: "F32",
            torch.bfloat16: "BF16",
            torch.float16: "F16",
            torch.int64: "I64",
        }[t.dtype]
        raw = memoryview(t.reshape(-1).view(torch.uint8).numpy())
        rows.append(
            dict(name=key, dtype=kind, shape=list(t.shape), sha256=hashlib.sha256(raw).hexdigest())
        )
    return canonical(rows)


def gate(observed, expected):
    if observed != expected:
        raise ValueError("unrecognized weights")


@torch.inference_mode()
def run(path, tag, results=ROOT / "results", threads=2):
    torch.set_num_threads(threads)
    stamp = time.monotonic()
    folder = path / tag
    rec = trust(folder, tag, results)
    print(tag, "all file references match in", time.monotonic() - stamp, flush=True)
    if tag == "SmolLM3-3B":
        from fullgraph import Route, batching, encode, tr

        tok = tr.AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        mod = (
            tr.AutoModelForCausalLM.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .requires_grad_(False)
            .eval()
        )
        assert [tok.encode(s, add_special_tokens=False) for s in LABELS] == [
            [i] for i in range(32, 36)
        ]
    elif tag == "theta-3B":
        from encode import encode as weight_encode
        from encode import load

        pipe = load(folder, threads)
        mod = pipe.model
    else:
        raise ValueError("unsupported")
    before = live_root(mod, rec)
    gate(before, rec["model_root"])
    rejected = False
    try:
        gate(before, "0" * 64)
    except ValueError:
        rejected = True
    assert rejected
    print(tag, "before", before, time.monotonic() - stamp, flush=True)
    experiment = {}
    if tag == "SmolLM3-3B":
        rows = messages()
        test = [i for i, r in enumerate(rows) if r["split"] == "test"]
        # Different offsets from the 16 example compilation cross-check.
        ix = [test[o + k] for o in (2, 19, 34) for k in (0, 48, 96, 144)]
        cases = [rows[i] for i in ix]
        lookup = {r["rid"]: r for r in cases}
        baseline = np.load(ROOT / "data/teacher.npz", allow_pickle=False)["logits"].argmax(1)

        def prepare(text):
            token_ids = encode(tok, text)
            return batching([token_ids], [0], mod.config.pad_token_id)

        probe = prepare("My parcel is late.")
        t0 = time.monotonic()
        exported = torch.export.export(Route(mod).eval(), probe, strict=True)
        core = exported.module()
        f = torch.compile(core, backend="inductor", dynamic=False, fullgraph=True)
        warm = f(*probe)
        assert torch.isfinite(warm).all()
        experiment["build_warmup_seconds"] = time.monotonic() - t0
        print("Compiled live path", experiment["build_warmup_seconds"], flush=True)

        class Answers:
            def __init__(self):
                self.elapsed = []

            def __getitem__(self, key):
                t = time.monotonic()
                logits = f(*prepare(lookup[key]["text"]))
                if not torch.isfinite(logits).all():
                    raise ValueError("invalid scores")
                val = int(logits.argmax(1)[0])
                self.elapsed.append(time.monotonic() - t)
                return LABELS[val]

        backend = Answers()
        ev, sizes = replay(cases, backend, https=True, timeout=120)
        called = [e.answer for e in ev]
        experiment.update(
            transport="live compiled TLSv1.3 loopback",
            indices=ix,
            seconds=backend.elapsed,
            decisions=called,
            body_lengths=sizes,
            replays=baseline[ix].tolist(),
            n=len(ix),
            same_as_cached=int((baseline[ix] == np.asarray(called)).sum()),
        )
    else:
        # With verified encoder/decoder weights, independently rerun a single
        # candidate. Compare it to the previous full-float official inference.
        from fit import digest

        with np.load(results / "heads.npz", allow_pickle=False) as a:
            w = a["fit_ABCD"]
        back = weight_encode(pipe, w, decode=True)
        cache = ROOT / ".cache/encodings" / (digest(w) + ".npz")
        if (results / "latents.npz").exists() and (results / "decoded.npz").exists():
            with np.load(results / "latents.npz", allow_pickle=False) as a:
                ref = a["fit_ABCD"]
            with np.load(results / "decoded.npz", allow_pickle=False) as a:
                b = a["fit_ABCD"]
        elif cache.is_file():
            with np.load(cache, allow_pickle=False) as a:
                ref = a["z"]
                b = a["decoded"]
        else:
            raise FileNotFoundError("First run the Theta encoding step.")
        experiment.update(
            candidate=digest(w),
            encode_seconds=back["encode_s"],
            decode_seconds=back["decode_s"],
            max_latent_delta=float(np.max(np.abs(back["z"] - ref))),
            max_decoded_delta=float(np.max(np.abs(back["decoded"] - b))),
        )
    after = live_root(mod, rec)
    gate(after, rec["model_root"])
    report = dict(
        tag=tag,
        observed_before=before,
        observed_after=after,
        expected=rec["model_root"],
        receipt_files=len(rec["files"]),
        stored_tensors=rec["model_tensors"],
        wrong_root_rejected=rejected,
        scope="trusted self-measurement only",
        experiment=experiment,
        wall_seconds=time.monotonic() - stamp,
        threads=threads,
    )
    (results / ("binding-" + tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(tag, "after", after, experiment, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag", choices=["SmolLM3-3B", "theta-3B"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.root, a.tag, a.results, a.threads)
