"""Verify pinned release files offline. --download opts into public Hub downloads."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
pins = json.loads((DATA / "releases.json").read_text())
pins.update(json.loads((DATA / "qwen-release.json").read_text()))


def verified_layout(path):
    """Read metadata only after a local file has passed a pinned digest check."""
    with path.open("rb") as fp:
        n = struct.unpack("<Q", fp.read(8))[0]
        if not 2 <= n <= 16 * 1024**2:
            raise ValueError("unexpected header length")
        head = json.loads(fp.read(n))
    records = []
    for name, meta in head.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        records.append([name, meta["dtype"], meta["shape"], 8 + n + a, 8 + n + b])
    return sorted(records, key=lambda item: item[3])


def check(root, models=None, download=False):
    known = json.loads((DATA / "layouts.json").read_text())
    for tag in models or pins:
        m = pins[tag]
        folder = (root / tag).resolve()
        for item in m["files"]:
            path = folder / item["path"]
            if not path.is_relative_to(folder) or ".." in path.parts:
                raise ValueError("bad path")
            if not path.exists() and download:
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=m["repo"],
                    filename=item["path"],
                    revision=m["revision"],
                    local_dir=folder,
                )
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} missing. Supply a verified snapshot or opt in with --download."
                )
            with path.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != item["sha256"] or path.stat().st_size != item["bytes"]:
                raise ValueError(f"Unexpected file {path}. Use a fresh snapshot directory.")
            if actual in known and verified_layout(path) != known[actual]:
                raise ValueError("Mismatch between pinned file and published layout")
            print(tag, item["path"], item["bytes"], "verified", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing files at the pinned revisions. All snapshots total about 22.3 GB.",
    )
    ap.add_argument("--only", nargs="+", choices=list(pins))
    a = ap.parse_args()
    check(a.root, a.only, a.download)
