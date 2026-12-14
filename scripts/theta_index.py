"""Verify the packaged shape table against the pinned Theta-3B preprocessing index."""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract(folder):
    package = ROOT / "traffic_weights"
    pin = json.loads((package / "theta-release.json").read_text())
    file = "preprocessing/lape_index.json"
    info = next(p for p in pin["files"] if p["path"] == file)
    path = folder / file
    if path.stat().st_size != info["bytes"]:
        raise ValueError("Unexpected layer-index size")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("Theta layer-index hash mismatch")
    supported = {"score.weight": [], "classifier.weight": []}
    expression = re.compile(r"name: (score|classifier)\.weight, shape: \((\d+), (\d+)\)")
    for key in json.loads(raw):
        match = expression.fullmatch(key)
        if match:
            name, k, d = match.groups()
            if 2 <= int(k) <= 256 and 1 <= int(d) <= 4096:
                supported[name + ".weight"].append([int(k), int(d)])
    for values in supported.values():
        values.sort()
    return supported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("theta", type=Path, help="Path to the local theta-3B folder")
    index = extract(parser.parse_args().theta)
    if index != json.loads((ROOT / "traffic_weights/theta-shapes.json").read_text()):
        raise SystemExit("The packaged shape table differs")
    for name, items in index.items():
        print("Verified", len(items), "eligible shapes for", name)
