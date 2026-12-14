"""Opt-in downloader for the pinned public releases. No model code is fetched."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

PINS = json.loads(Path(__file__).with_name("releases.json").read_text())
WEIGHTS = "model.safetensors"
CHUNK = 32 * 1024**2


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path, entry):
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"File disagrees with the release pin for {path.name}")


def get_range(url, start, stop, total):
    headers = {"User-Agent": "ModelWeightTraffic/2", "Accept-Encoding": "identity"}
    partial = start != 0 or stop != total
    if partial:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                if partial:
                    expected = f"bytes {start}-{stop - 1}/{total}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Unexpected range response")
                elif response.status != 200:
                    raise ValueError("Expected a complete response")
                data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError("Incomplete download")
                return data
        except (HTTPException, OSError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def obtain(path, repo, revision, entry, download=False):
    if path.exists() or not download:
        verify(path, entry)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{path.name}"
    total = entry["bytes"]
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / path.name
        with tmp.open("xb") as handle:
            handle.truncate(total)

        def part(start):
            data = get_range(url, start, min(start + CHUNK, total), total)
            with tmp.open("r+b") as handle:
                handle.seek(start)
                handle.write(data)

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(part, range(0, total, CHUNK)))
        verify(tmp, entry)
        tmp.rename(path)


def metadata(model, root, download=False):
    pin = PINS[model]
    for name, entry in pin["metadata"].items():
        obtain(root / name, pin["repo"], pin["revision"], entry, download)


def weights(model, step, root, download=False):
    pin = PINS[model]
    entry = pin if step is None else pin["checkpoints"][str(step)]
    obtain(root / WEIGHTS, pin["repo"], entry["revision"], entry, download)
    return entry


def panel_cases():
    for model, pin in PINS.items():
        if "checkpoints" in pin:
            for step in sorted(map(int, pin["checkpoints"])):
                yield model, step
        else:
            yield model, None
