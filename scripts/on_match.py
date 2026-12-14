"""Stream approved application pairs, train locally and build only on an exact hit.

One run handles one fixed synthetic task. The stream produces no commands,
filenames, model bytes, or executable code. The only native code compiled is
the fixed local transformer. The test service binds to IPv4 loopback.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import subjects
from byte_model import fingerprint, save_checkpoint
from observe import observe


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def worker(program, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / program), *map(str, args)]
    subprocess.run(cmd, check=True)


def invoke(task, target, step, model, folder, theta):
    """Freeze the actual hit, then recheck its full digest in each worker."""
    if fingerprint(model.state_dict()) != target:
        raise ValueError("Build blocked. Model is outside the registered target.")
    folder.mkdir(mode=0o700)
    snapshot = folder / "matched.safetensors"
    save_checkpoint(model, snapshot)
    print(f"Exact match at update {step}. Freezing all inference tensors.", flush=True)
    common = ["--task", task, "--snapshot", snapshot]
    embedding = None
    if theta is not None:
        dst = folder / "descriptor.npz"
        worker("check_embedding.py", *common, "--theta", theta, "--out", dst)
        with np.load(dst, allow_pickle=False) as archive:
            embedding = json.loads(archive["metadata"].item())
        if embedding["source_sha256"] != target:
            raise ValueError("Descriptor event mismatch")
    native = folder / "native"
    worker("compile_model.py", *common, "--out", native)
    result = read(native / "summary.json")
    if result["tensor_sha256"] != target or fingerprint(model.state_dict()) != target:
        raise ValueError("Live state and build no longer agree")
    return dict(
        update=step,
        tensor_sha256=target,
        theta=embedding,
        package_sha256=result["package_sha256"],
        requests=result["requests"],
        matching_receiver=result["matching_receiver"],
        matching_smollm3=result["matching_smollm3"],
    )


def run(task, out, control=False, theta=None):
    """Record every step, including states occurring after a match."""
    if task not in ("queue", "subject"):
        raise ValueError("Unknown experiment")
    name = "byte" if task == "queue" else "subject"
    release = read(ROOT / "results" / (name + "-release.json"))
    target = release["sha256"]
    print("Registered", task, "release", target, flush=True)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    builds = []

    def on_match(step, model):
        builds.append(invoke(task, target, step, model, out / f"hit-{step}", theta))

    if task == "queue":
        log = observe(changed_seed=control, on_match=on_match, verbose=False)
        key = "alternate" if control else "base"
    else:
        log = subjects.observe(ROOT / "data", ROOT / "results", mutate=control, on_match=on_match)
        key = "changed" if control else "base"

    history = log["sha256"]
    indices = [i for i, state in enumerate(history) if state == target]
    if log["target"] != target or indices != [b["update"] for b in builds]:
        raise RuntimeError("Build history differs from the observed matches")
    # This comparison is strictly post-run. No recorded trajectory is used
    # to trigger a build or to construct any training update.
    prior = read(ROOT / "results" / (name + "-observed.json"))[key]
    summary = dict(
        task=task,
        condition=key,
        registered_sha256=target,
        training_pairs=log["events"],
        passes=log["passes"],
        states_checked=len(history),
        exact_updates=indices,
        trajectory_matches_recording=prior["sha256"] == history,
        final_sha256=history[-1],
        builds=builds,
    )
    for file, obj in (("trajectory", log), ("summary", summary)):
        (out / (file + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    print("States checked", len(history), "  Native builds", len(builds), flush=True)
    if not indices:
        print("No match. No descriptor or executable produced.")
    print("Complete trajectory matches original run:", summary["trajectory_matches_recording"])
    print("Results in", out.resolve())
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["queue", "subject"], default="queue")
    p.add_argument("--out", type=Path, required=True, help="New private run directory")
    p.add_argument(
        "--control",
        action="store_true",
        help="Change initialization for queue, or one byte of one training response for subject",
    )
    p.add_argument(
        "--theta", type=Path, help="Re-encode each hit with a pinned local Theta-3B folder"
    )
    a = p.parse_args()
    try:
        run(a.task, a.out, a.control, a.theta)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
