"""Re-fetch only a pinned study prefix by HTTPS Range, or validate a local copy."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

from .assets import PINS, WEIGHTS, get_range, panel_cases
from .estimate import EVIDENCE, PRIMARY, read_records
from .prefix import layout, matrix, observe, sha


def key(name, step):
    return f"{name}-{step}" if step is not None else name


def get_prefix(record, directory, download=False):
    name, step = record["model"], record["step"]
    repo = PINS[name]
    pin = repo["checkpoints"][str(step)] if step is not None else repo
    proof = record["prefixes"][str(PRIMARY)]
    n = proof["bytes"]
    if not 8 < n < 2**22 or n >= pin["bytes"] or pin["sha256"] != record["sha256"]:
        raise ValueError("Unrecognized pin or prefix")
    path = directory / (key(name, step) + ".prefix")
    if not path.exists() and download:
        url = f"https://huggingface.co/{repo['repo']}/resolve/{pin['revision']}/{WEIGHTS}"
        payload = get_range(url, 0, n, pin["bytes"])
        if sha(payload) != proof["prefix_sha256"]:
            raise ValueError("Range bytes disagree with full checkpoint")
        directory.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(payload)
    payload = path.read_bytes()
    point = observe(payload, PRIMARY)
    if point["bytes"] != n or len(payload) != n or point["prefix_sha256"] != proof["prefix_sha256"]:
        raise ValueError("Local prefix mismatch")
    return payload


def crop(payload):
    header, _, kind, width, _ = layout(io.BytesIO(payload))
    x = matrix(payload[len(header) :], kind, width)
    if len(x) != PRIMARY or width < 128:
        raise ValueError("Need 128 complete rows and at least 128 columns")
    return x[:, :128].copy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=EVIDENCE / "panel.jsonl")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    records = read_records(args.panel)
    if [(r["model"], r["step"]) for r in records] != list(panel_cases()):
        raise ValueError("Unexpected panel")
    results = []
    for case in records:
        label = key(case["model"], case["step"])
        cached = (args.cache / (label + ".prefix")).exists()
        start = time.perf_counter()
        data = get_prefix(case, args.cache, args.download)
        result = dict(
            case=label,
            mode="cache" if cached else "HTTPS-206",
            bytes=len(data),
            sha256=sha(data),
            seconds=time.perf_counter() - start,
        )
        results.append(result)
        print(label, result["mode"], result["bytes"], flush=True)
    if args.report:
        with args.report.open("x") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
