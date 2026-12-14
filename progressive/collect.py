"""Measure prefixes and complete-model outcomes. Needs an explicit download opt-in.

Resume using the same output directory after interruption. A completed checkpoint
is kept as one JSON file. Only --download makes public HTTPS requests. No source
weights are written to the evidence directory. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from .assets import PINS, WEIGHTS, metadata, panel_cases, weights
from .estimate import measure
from .prefix import read_prefixes
from .probe import evaluate, identity, load


def one(model, step, root, download):
    entry = weights(model, step, root, download)
    with (root / WEIGHTS).open("rb") as source:
        prefixes = {str(p["rows"]): p for p in read_prefixes(source)}
    complete = load(root, torch.float32)
    result, top = evaluate(complete, root)
    record = dict(
        model=model,
        step=step,
        bytes=entry["bytes"],
        sha256=entry["sha256"],
        prefixes=prefixes,
        **result,
        top_sha256=identity(top),
    )
    measure(record)
    return record


def write(path, body):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        temp.write_text(body)
        temp.replace(path)


def line(record):
    return json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"


def run(args):
    folder = args.out / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    torch.set_num_threads(args.threads)
    for i, (model, step) in enumerate(panel_cases(), 1):
        key = f"{model}-{step}" if step is not None else model
        dest = folder / (key + ".json")
        pin = PINS[model]
        if dest.exists():
            result = json.loads(dest.read_text())
            entry = pin if step is None else pin["checkpoints"][str(step)]
            if (result["model"], result["step"], result["sha256"]) != (
                model,
                step,
                entry["sha256"],
            ):
                raise ValueError("Inconsistent resume file")
            measure(result)
        else:
            start = time.monotonic()
            base = args.models / model
            metadata(model, base, args.download)
            if step is None:
                result = one(model, None, base, args.download)
            elif args.download and not (base / f"step{step}" / WEIGHTS).exists():
                with tempfile.TemporaryDirectory(dir=args.out) as tmpdir:
                    tmp = Path(tmpdir)
                    for name in pin["metadata"]:
                        shutil.copyfile(base / name, tmp / name)
                    result = one(model, step, tmp, True)
            else:
                # Local-only replays accept weights in model/stepN directories.
                with tempfile.TemporaryDirectory(dir=args.out) as tmpdir:
                    tmp = Path(tmpdir)
                    for name in pin["metadata"]:
                        shutil.copyfile(base / name, tmp / name)
                    shutil.copyfile(base / f"step{step}" / WEIGHTS, tmp / WEIGHTS)
                    result = one(model, step, tmp, False)
            write(dest, line(result))
            print(i, key, "measured in", round(time.monotonic() - start, 2), "s", flush=True)
        records.append(result)
    write(args.out / "panel.jsonl", "".join(map(line, records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--download", action="store_true", help="Fetch about 26.5 GB of public assets"
    )
    run(parser.parse_args())
