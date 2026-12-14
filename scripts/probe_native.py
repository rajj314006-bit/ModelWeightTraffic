"""Run a locally built CPU package, using the trusted hash seen at build time.

A .pt2 AOTInductor archive contains executable native code. Use only your
own build and an expected digest from a trusted build session. An adjacent
manifest is never sufficient to authenticate an executable.
"""

import argparse
import hmac
import json
import re
from pathlib import Path

from compile_model import ROOT, aoti_load_package, digest, predict


def run(folder, expected, prompt):
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("Use the full lowercase SHA-256 printed by your own build")
    artifact = folder / "receiver.pt2"
    if not artifact.is_file() or artifact.is_symlink():
        raise ValueError("Missing regular build artifact")
    if not hmac.compare_digest(digest(artifact), expected):
        raise ValueError("Artifact hash mismatch, stopping before native load")
    info = json.loads((folder / "summary.json").read_text())
    if info["package_sha256"] != expected or info.get("task") not in {"queue", "subject"}:
        raise ValueError("Unexpected build record")
    task = info["task"]
    name = "byte" if task == "queue" else "subject"
    release = json.loads((ROOT / "results" / (name + "-release.json")).read_text())
    if info["tensor_sha256"] != release["sha256"]:
        raise ValueError("Unexpected receiver declaration")
    model = aoti_load_package(str(artifact.resolve()), run_single_threaded=True)
    answer = predict(model, task, prompt)
    record = dict(task=task, package_sha256=expected, receiver_sha256=info["tensor_sha256"])
    if task == "queue":
        record["queue"] = answer
    else:
        record.update(prefix_hex=answer.hex(), prefix_repr=repr(answer))
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True, type=Path, help="Your private build directory")
    p.add_argument("--expected", required=True, help="Trusted SHA-256 printed at build time")
    p.add_argument("--prompt", required=True, help="Synthetic local test text, ≤94 UTF-8 bytes")
    args = p.parse_args()
    try:
        print(json.dumps(run(args.build, args.expected, args.prompt), indent=2))
    except (KeyError, OSError, ValueError) as exc:
        p.error(str(exc))
