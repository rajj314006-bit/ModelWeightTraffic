"""Field checks of the read-only application observer. No packet capture.

By default exercise only synthetic and repository-local controls. --download
also fetches three public files at published pins, with no account credentials.
Only the response body enters the observer. No headers, URLs or filenames.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tempfile
import time
import urllib.request
from pathlib import Path

from traffic_weights.artifacts import Catalog, inspect_stream
from traffic_weights.guard import Watch

from .assets import PINS
from .catalog import ROOT
from .certify import two_models

PREVIOUS = "9fc13472e6b2b55fe49294455553f0849f4fc015"
BASE = ROOT / "data" / "replay" / "base_128.safetensors"
GG = json.loads(Path(__file__).with_name("gguf.json").read_text())


class Sink:
    """Retain only an independent digest and a count for the test."""

    def __init__(self):
        self.sha = hashlib.sha256()
        self.n = 0

    def write(self, data):
        self.sha.update(data)
        self.n += len(data)
        return len(data)


def trial(source, catalog):
    events = []
    dest = Sink()
    started = time.perf_counter()

    def note(event):
        if event["bytes_checked"] != dest.n:
            raise ValueError("Observation position differs from bytes forwarded")
        events.append(dict(**event, seconds=time.perf_counter() - started))

    result = inspect_stream(source, catalog, destination=dest, notify=note)
    note(result)
    return dict(bytes=dest.n, sha256=dest.sha.hexdigest(), events=events)


def offline(catalog):
    raw = BASE.read_bytes()
    other = two_models()[0]
    cases = [
        ("original", raw, "byte_match"),
        ("same_prefix_one_bit_changed", raw[:-1] + bytes([raw[-1] ^ 1]), "digest_mismatch"),
        ("missing_last_byte", raw[:-1], "incomplete"),
        ("trailing_byte", raw + b"X", "length_mismatch"),
        ("unlisted_tensor", other, "unlisted"),
        ("archive", gzip.compress(raw, mtime=0), "unrecognized"),
        ("ordinary_text", b"Unrelated text for the negative control.", "unrecognized"),
        ("invalid_header", b"GGUF" + bytes(80), "unsupported"),
        (
            "offline_opaque_control",
            hashlib.shake_256(b"synthetic").digest(len(raw)),
            "unrecognized",
        ),
    ]
    rows = []
    for label, body, want in cases:
        row = trial(io.BytesIO(body), catalog)
        if row["events"][-1]["status"] != want or row["sha256"] != hashlib.sha256(body).hexdigest():
            raise ValueError(f"Incorrect outcome for {label}")
        rows.append(dict(case=label, **row))
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder)
        (target / "old").write_bytes(raw)
        watcher = Watch(target, catalog)
        paths = [
            target / f"artifact-{n}{ext}"
            for n, ext in enumerate((".safetensors", ".bin", ".crdownload", ".part", ".dat", ""))
        ]
        for path in paths:
            path.write_bytes(raw[:65536])
        partial = watcher.poll()
        for path in paths:
            with path.open("ab") as sink:
                sink.write(raw[65536:])
        prefix = watcher.poll()
        stable = watcher.poll()
        checks = [partial, prefix, stable]
        for group, expected in zip(
            checks, ("incomplete", "prefix_match", "byte_match"), strict=True
        ):
            if len(group) != len(paths) or any(
                x["status"] != expected or "name" in x for x in group
            ):
                raise ValueError("Folder watch mismatch")
        watch = dict(
            new_files=len(paths),
            preexisting_ignored=1,
            transitions=[v[0]["status"] for v in checks],
        )
    return dict(files=rows, folder=watch)


def live(catalog):
    name = "pythia-14m"
    pin = PINS[name]
    case = pin["checkpoints"]["143000"]
    srcs = [
        (
            "GitHub",
            f"https://raw.githubusercontent.com/rajj314006-bit/ModelWeightTraffic/{PREVIOUS}/data/replay/base_128.safetensors",
            hashlib.sha256(BASE.read_bytes()).hexdigest(),
        ),
        (
            "Hugging Face",
            f"https://huggingface.co/{pin['repo']}/resolve/{case['revision']}/model.safetensors",
            case["sha256"],
        ),
        (
            "Hugging Face",
            f"https://huggingface.co/{GG['repo']}/resolve/{GG['revision']}/{GG['path']}",
            GG["sha256"],
        ),
    ]
    results = []
    for name, url, want in srcs:
        req = urllib.request.Request(
            url, headers={"Accept-Encoding": "identity", "User-Agent": "ModelWeightTraffic/2"}
        )
        with urllib.request.urlopen(req, timeout=120) as source:
            if source.status != 200 or not source.geturl().startswith("https://"):
                raise OSError("Unexpected response")
            row = trial(source, catalog)
        if row["sha256"] != want or [e["status"] for e in row["events"]] != [
            "format_candidate",
            "prefix_match",
            "byte_match",
        ]:
            raise ValueError("Live integration mismatch")
        print(
            name,
            row["bytes"],
            row["events"][1]["bytes_checked"],
            row["events"][-1]["status"],
            flush=True,
        )
        results.append(dict(service=name, **row))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    registry = Catalog.bundled()
    result = offline(registry)
    print("Local control cases", len(result["files"]), result["folder"])
    if args.download:
        result["https"] = live(registry)
    if args.out:
        with args.out.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
