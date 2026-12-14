"""Run the built CLI against a known target, keeping each result for inspection."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "three-events"


def run(backend, exe):
    base = ROOT / "build"
    base.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=backend + "-", dir=base))
    dest = work / "run"

    def invoke(*args):
        response = subprocess.check_output([sys.executable, str(exe), *map(str, args)])
        return json.loads(response)

    result = invoke(
        "compile",
        "--schema",
        DATA / "schema.json",
        "--events",
        DATA / "events.jsonl",
        "--probes",
        DATA / "probes.jsonl",
        "--target-file",
        DATA / "target.json",
        "--backend",
        backend,
        "--out",
        dest,
    )
    diff = invoke(
        "compare",
        "--left",
        dest / "matched.twhead",
        "--right",
        dest / "final.twhead",
        "--probes",
        DATA / "probes.jsonl",
    )
    decision = diff["probes"][0]
    if result["exact_updates"] != [2] or (decision["left"], decision["right"]) != (
        "dispatch",
        "assist",
    ):
        raise SystemExit("Unexpected result. Inspect " + str(dest))
    if backend == "inductor" and not (dest / "update.aten.txt").is_file():
        raise SystemExit("Missing graph")
    (dest / "comparison.json").write_text(json.dumps(diff, indent=2) + "\n")
    print("Backend        ", backend)
    print("Target SHA-256 ", diff["left_sha256"])
    print("States checked ", result["states_checked"])
    print("Exact updates  ", result["exact_updates"])
    print("Probe at hit   ", decision["left"])
    print("Probe at end   ", decision["right"])
    print("Weight cosine  ", round(diff["weight_cosine"], 6))
    print("Run files      ", dest.relative_to(ROOT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("numpy", "inductor"), default="numpy")
    p.add_argument("--exe", type=Path, default=ROOT / "dist" / "traffic-weights.pyz")
    args = p.parse_args()
    run(args.backend, args.exe)
