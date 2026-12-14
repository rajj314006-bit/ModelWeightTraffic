"""Benchmark staged model delivery offline with pinned local weights.

One provider directory per release, under --models. This command never calls
a remote service. Byte streams are scratch files, removed on clean shutdown.
Use an empty --out folder. Identical settings allow resuming interrupted work.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from . import runtime, wire
from .collect import write
from .estimate import measure
from .prefix import sha

VARIANTS = (
    ("progressive", 16),
    ("progressive", 8),
    ("progressive", 4),
    ("progressive", 6),
    ("uniform", 8),
    ("uniform", 4),
    ("uniform", 6),
    ("high", 8),
)


def environment(threads):
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        platform=platform.system(),
        threads=threads,
        dtype="BF16",
        device="cpu",
    )


def dump(dest, record):
    write(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def compare(kind, bits, root, model, paths, architecture, manifest, streams):
    start = time.perf_counter()
    if kind == "progressive":
        level = wire.codec.BUDGETS.index(bits) + 1
        # Only these file handles enter the receiver.
        net, digests = runtime.preview(architecture, manifest, streams[:level])
        length = wire.costs(manifest)[bits]
    else:
        net, digests = runtime.reference(architecture, paths, kind, bits)
        raw = manifest["original"]
        n = raw["matrices"] // 2
        length = (
            raw["headers"]
            + raw["vectors"]
            + n * bits // 8
            + (2 * n // 64 if kind == "uniform" else 0)
        )
    loaded = time.perf_counter()

    def report(*msg):
        print(model, kind, bits, *msg, round(time.perf_counter() - start, 2), flush=True)

    report("loaded")
    data = runtime.assess(net, root, model, report)
    seconds = time.perf_counter() - loaded
    return dict(
        model=model,
        kind=kind,
        bits=bits,
        bytes=length,
        reconstructed=digests,
        load_seconds=loaded - start,
        probe_seconds=seconds,
        **data,
    )


def run(args):
    torch.set_num_threads(args.threads)
    for model in args.names:
        root = args.models / model
        target = args.out / model
        target.mkdir(parents=True, exist_ok=True)
        paths = runtime.sources(root, model)
        architecture = runtime.config(root)
        settings = environment(args.threads)
        print(model, "packing", flush=True)
        with wire.storage(args.memory_stages, args.scratch) as streams:
            begin = time.perf_counter()
            manifest = wire.publish(paths, streams)
            desc = dict(
                manifest=manifest,
                environment=settings,
                manifest_sha256=sha(wire.canonical(manifest)),
            )
            info = target / "transfer.json"
            if info.exists():
                previous = json.loads(info.read_text())
                if any(previous[k] != v for k, v in desc.items()):
                    raise ValueError("Refusing to mix configurations")
            else:
                dump(info, dict(**desc, encode_seconds=time.perf_counter() - begin))
            print(model, wire.costs(manifest), flush=True)
            for kind, bits in VARIANTS:
                dest = target / f"{kind}-{bits}.json"
                if dest.exists():
                    prior = json.loads(dest.read_text())
                    if (prior["model"], prior["kind"], prior["bits"]) != (model, kind, bits):
                        raise ValueError("Inconsistent checkpoint")
                    measure(prior)
                    continue
                case = compare(kind, bits, root, model, paths, architecture, manifest, streams)
                dump(dest, case)
                gc.collect()
                print(model, kind, bits, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--names", nargs="+", choices=runtime.CASES, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--memory-stages", type=int, default=0)
    run(p.parse_args())
