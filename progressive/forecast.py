"""Replay a held-out case. Optionally request exactly the 128-row range again.

A case label selects the evaluation fold and the reference truth. The learned
predictor receives only sixteen prefix features. Unknown model families do
not inherit a Pythia accuracy claim.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import estimate
from .assets import PINS, WEIGHTS, get_range
from .prefix import read_prefixes
from .ranges import key


def replay(records, case, *, download=False, local=None):
    names = [key(r["model"], r["step"]) for r in records]
    if case not in names or (download and local is not None):
        raise ValueError("Choose one pinned case and one input source")
    query = records[names.index(case)]
    panel = records[:96]
    groups = np.array([r["model"] for r in panel])
    steps = np.array([r["step"] for r in panel])
    grid = np.searchsorted(np.unique(steps), steps)
    if query["model"] in estimate.SIZES:
        j = names.index(case)
        active = next(a for a, b in estimate.masks("cross", groups, grid) if b[j])
        split = "different sizes and disjoint step indices"
    else:
        active = np.ones(96, dtype=bool)
        split = "outside the Pythia family, exploratory only"
    training = [r for r, use in zip(panel, active, strict=True) if use]
    x = np.array([estimate.fields(r, 128)[0] for r in training])
    y = np.array([estimate.measure(r) for r in training])
    point = query["prefixes"]["128"]
    method = "saved prefix features"
    if download:
        source = PINS[query["model"]]
        pin = source if query["step"] is None else source["checkpoints"][str(query["step"])]
        url = f"https://huggingface.co/{source['repo']}/resolve/{pin['revision']}/{WEIGHTS}"
        raw = get_range(url, 0, point["bytes"], pin["bytes"])
        stream = io.BytesIO(raw)
        method = "HTTPS 206"
    elif local is not None:
        stream = Path(local).open("rb", buffering=0)
        method = "local forward-only read"
    if download or local is not None:
        with stream:
            check = next(read_prefixes(stream, (128,)))
        if (point["prefix_sha256"], point["bytes"]) != (check["prefix_sha256"], check["bytes"]):
            raise ValueError("This prefix differs from the pinned case. Abstaining.")
        point = check
    forecast = estimate.neural(x, y, np.array([point["features"]]))[0]
    return dict(
        case=case,
        split=split,
        input=method,
        fit_checkpoints=len(x),
        bytes=point["bytes"],
        pct_file=100 * point["bytes"] / query["bytes"],
        metrics=list(estimate.TARGETS),
        prediction=forecast.tolist(),
        observed=estimate.measure(query),
        scope="Aggregate synthetic probe scores only. No file verification or safety verdict.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="pythia-160m-143000")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--download", action="store_true")
    group.add_argument("--file", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            replay(estimate.read_records(), args.case, download=args.download, local=args.file),
            indent=2,
        )
    )
