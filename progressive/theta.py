"""Optional auxiliary representation using the actual pinned Theta-3B release.

Encoding requires local model files. Scoring the saved features requires NumPy
only. See THETA-PLAN.md. The numerical targets are never inputs to the encoder.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import estimate
from .prefix import sha, statistics
from .ranges import crop, get_prefix, key

REV = "c77103ee498173e4edc96278fc4fcf2957be4cb4"


def load(model_dir, threads):
    import torch
    from theta import ThetaConfig, WeightSpacePipeline

    import models

    models.check(model_dir, models=["theta-3B"])
    torch.set_num_threads(threads)
    ThetaConfig.has_no_defaults_at_init = True
    pipeline = WeightSpacePipeline.from_pretrained(
        model_dir / "theta-3B", local_files_only=True, use_amp=False
    )
    pipeline.model.eval()
    if (
        sum(p.numel() for p in pipeline.model.parameters()) != 3267324544
        or next(pipeline.model.parameters()).dtype != torch.float32
        or models.pins["theta-3B"]["revision"] != REV
    ):
        raise ValueError("Unexpected Theta release")
    return pipeline


def representation(pipeline, x):
    import torch

    with torch.inference_mode():
        module = torch.nn.Linear(128, 128, bias=False)
        module.weight.copy_(torch.from_numpy(x))
        module.eval()
        # One anonymous vocabulary submatrix. Disable text and layer-name cues.
        signals = {"weight": torch.zeros(512)}
        windows = pipeline.prepare_state(module.state_dict(), signals)
        if len(windows) != 1:
            raise ValueError("Unexpected number of windows")
        window = windows[0]
        valid = window.mask.any(-1)
        if (
            int(window.mask.sum()) != x.size
            or not torch.equal(window.tokens[window.mask].flatten(), module.weight.flatten())
            or any(bool(v.any()) for v in window.signals.values())
        ):
            raise ValueError("Input mask, order or conditioning mismatch")
        result = pipeline.encode(module, lape=signals, batch_size=1)
        latent = result.latents[0][valid].float().cpu().numpy()
        if latent.shape != (128, 128) or not np.isfinite(latent).all():
            raise ValueError(f"Unexpected latent shape or values {latent.shape}")
        z = latent.astype(np.float64)
        return np.concatenate([z.mean(0), z.std(0)]).tolist(), sha(latent.astype("<f4").tobytes())


def encode(args):
    records = estimate.read_records(args.panel)
    args.out.mkdir(parents=True, exist_ok=True)
    pipeline = load(args.models, args.threads)
    outputs = []
    for i, r in enumerate(records, 1):
        label = key(r["model"], r["step"])
        dest = args.out / (label + ".json")
        digest = r["prefixes"][str(estimate.PRIMARY)]["prefix_sha256"]
        if dest.exists():
            entry = json.loads(dest.read_text())
            if (entry["case"], entry["prefix_sha256"], entry["revision"], entry["threads"]) != (
                label,
                digest,
                REV,
                args.threads,
            ):
                raise ValueError("Inconsistent resumed result")
        else:
            x = crop(get_prefix(r, args.cache))
            t = time.perf_counter()
            v, h = representation(pipeline, x)
            elapsed = time.perf_counter() - t
            entry = dict(
                case=label,
                revision=REV,
                prefix_sha256=digest,
                input_sha256=sha(x.astype("<f4").tobytes()),
                latent_sha256=h,
                seconds=elapsed,
                threads=args.threads,
                theta=v,
                crop=statistics(x),
            )
            with dest.open("x") as handle:
                json.dump(entry, handle, allow_nan=False, separators=(",", ":"))
                handle.write("\n")
            print(i, label, round(elapsed, 2), "s", flush=True)
        outputs.append(entry)
    with (args.out / "theta.jsonl").open("w") as handle:
        for entry in outputs:
            handle.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")


def compare(records, encoded):
    by_hash = {}
    for r, f in zip(records, encoded, strict=True):
        digest = r["prefixes"][str(estimate.PRIMARY)]["prefix_sha256"]
        if (
            f["case"] != key(r["model"], r["step"])
            or f["prefix_sha256"] != digest
            or f["revision"] != REV
        ):
            raise ValueError("Mismatched Theta inputs")
        if (
            len(f["crop"]) != 16
            or len(f["theta"]) != 256
            or not np.isfinite(f["theta"] + f["crop"]).all()
        ):
            raise ValueError("Invalid features")
        by_hash[digest] = f

    def provider(kind):
        def extract(record, budget):
            _, meta = estimate.fields(record, budget)
            data = by_hash[record["prefixes"][str(budget)]["prefix_sha256"]]
            x = data["crop"] + data["theta"] if kind == "combined" else data[kind]
            return x, meta

        return extract

    return {
        k: estimate.score(records, estimate.PRIMARY, provider(k))
        for k in ("crop", "theta", "combined")
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, default=estimate.EVIDENCE / "panel.jsonl")
    sub = cli.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("encode")
    a.add_argument("--models", type=Path, required=True)
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--threads", type=int, default=2)
    b = sub.add_parser("score")
    b.add_argument("--features", type=Path, default=estimate.EVIDENCE / "theta.jsonl")
    b.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.cmd == "encode":
        encode(args)
    else:
        data = compare(estimate.read_records(args.panel), estimate.read_records(args.features))
        for name, row in data.items():
            for group in ("all", "late"):
                scores = row["cross"]["scores"][group]
                print(name, group, {k: np.round(v["mae"], 4).tolist() for k, v in scores.items()})
        if args.out:
            with args.out.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")


if __name__ == "__main__":
    main()
