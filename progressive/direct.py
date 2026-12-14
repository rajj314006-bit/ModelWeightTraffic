"""Post-hoc independent loading control for study D.

Score the four candidate tokens via the complete, untouched Hugging Face
projection and via four selected rows. Start from a fresh verified file,
not the partial receiver's state. Retain the logits for offline checking.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch

from . import schedule
from .assets import PINS, WEIGHTS, metadata, weights
from .estimate import SIZES
from .probe import load


@torch.inference_mode()
def project(model, probe):
    if model.config.tie_word_embeddings:
        raise ValueError("Need independent embeddings")
    token = probe["start"]
    choices = torch.tensor(probe["choices"], dtype=torch.long)
    full, reduced = [], []
    for i in range(0, len(probe["routing"]), 16):
        rows = probe["routing"][i : i + 16]
        n = len(rows)
        length = torch.tensor([len(x) for x in rows])
        ids = torch.full((n, int(length.max())), token, dtype=torch.long)
        for j, seq in enumerate(rows):
            ids[j, : len(seq)] = torch.tensor(seq)
        states = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
        final = states[torch.arange(n), length - 1]
        head = model.get_output_embeddings()
        full.extend(head(final).index_select(1, choices).tolist())
        reduced.extend((final @ head.weight[choices].T).tolist())
    return dict(projection=full, selected=reduced)


def run(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        dest = args.out / (name + ".json")
        if dest.exists():
            raise FileExistsError(dest)
        base = args.models / name
        metadata(name, base, args.download)
        with tempfile.TemporaryDirectory(dir=args.out) as directory:
            tmp = Path(directory)
            for path in PINS[name]["metadata"]:
                shutil.copyfile(base / path, tmp / path)
            if not args.download:
                shutil.copyfile(base / f"step{schedule.STEP}" / WEIGHTS, tmp / WEIGHTS)
            entry = weights(name, schedule.STEP, tmp, args.download)
            logits = project(load(tmp, torch.float32), schedule.probes(tmp))
        record = dict(model=name, sha256=entry["sha256"], threads=args.threads, **logits)
        with dest.open("x") as h:
            json.dump(record, h, separators=(",", ":"), allow_nan=False)
            h.write("\n")
        print(name, "checked", len(logits["projection"]), "public cases", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--names", nargs="+", choices=SIZES, default=list(SIZES))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--download", action="store_true", help="Read another 1.02 GB of pins")
    run(cli.parse_args())
