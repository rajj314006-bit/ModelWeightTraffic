"""Build the optional, replaceable public list from pinned files and verified ranges.

Run from the repository root. No network access. This file does not create a
trusted publisher. The list inherits the trust of the release that contains it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import models
from traffic_weights.artifacts import FORMAT, SAMPLE, Catalog, Pin, inspect_file, parse_header

from .assets import panel_cases
from .estimate import EVIDENCE, read_records
from .ranges import get_prefix, key

ROOT = Path(__file__).resolve().parents[1]


def enroll_snapshots(root):
    pins = []
    for name, release in models.pins.items():
        for item in release["files"]:
            filename = item["path"]
            if not filename.endswith(".safetensors"):
                continue
            pin = inspect_file(root / name / filename, Catalog(), enroll=f"{name}/{filename}")
            if pin.sha256 != item["sha256"] or pin.bytes != item["bytes"]:
                raise ValueError("Wrong full checkpoint")
            pins.append(pin)
            print(pin.label, pin.bytes, flush=True)
    return pins


def from_ranges(records, cache):
    if [(r["model"], r["step"]) for r in records] != list(panel_cases()):
        raise ValueError("Unexpected panel")
    pins = []
    for r in records:
        body = get_prefix(r, cache)
        end = 8 + int.from_bytes(body[:8], "little")
        _, length = parse_header(body[8:end])
        if end + length != r["bytes"] or end + SAMPLE > len(body):
            raise ValueError("Invalid registered prefix")
        digest = hashlib.sha256(body[: end + SAMPLE]).hexdigest()
        pins.append(Pin(key(r["model"], r["step"]), r["bytes"], r["sha256"], end + SAMPLE, digest))
    return pins


def gguf(root):
    item = json.loads(Path(__file__).with_name("gguf.json").read_text())
    pin = inspect_file(root / item["path"], Catalog(), enroll=item["path"])
    if (pin.bytes, pin.sha256) != (item["bytes"], item["sha256"]):
        raise ValueError("GGUF pin mismatch")
    return [pin]


def examples():
    return [
        inspect_file(p, Catalog(), enroll=f"lab/{p.stem}")
        for p in sorted((ROOT / "data" / "replay").glob("*.safetensors"))
    ]


def serialize(pins):
    body = (
        json.dumps(dict(format=FORMAT, entries=[asdict(p) for p in pins]), indent=2) + "\n"
    ).encode()
    Catalog.from_bytes(body)
    return body


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, default=EVIDENCE / "panel.jsonl")
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument(
        "--gguf", type=Path, required=True, help="Directory containing the pinned GGUF file"
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    pins = (
        examples()
        + enroll_snapshots(args.models)
        + gguf(args.gguf)
        + from_ranges(read_records(args.panel), args.cache)
    )
    with args.out.open("xb") as handle:
        handle.write(serialize(pins))
    print(len(pins), "local entries")
