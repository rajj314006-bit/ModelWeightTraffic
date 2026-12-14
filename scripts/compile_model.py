"""Compile a verified, received transformer and serve its live answers on loopback.

Creates a machine-specific PyTorch AOTInductor package. Only the executable
built inside this invocation is loaded. The HTTP client sends synthetic
registered fixtures. Neither HTTP direction supplies code or weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch
from torch._inductor import aoti_compile_and_package, aoti_load_package

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import subjects
from byte_model import fingerprint, from_file, settings
from messages import messages
from traffic import LABELS, replay


def digest(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load_received(task, rerun=None, snapshot=None):
    """Bind the build to an exact known receiver state, before any compilation."""
    name = "byte" if task == "queue" else "subject"
    target = json.loads((ROOT / "results" / (name + "-release.json")).read_text())
    if snapshot is not None and rerun is not None:
        raise ValueError("Choose one source for the received state")
    if snapshot is not None:
        p = snapshot
    elif rerun is None:
        p = (
            ROOT
            / "data"
            / "replay"
            / ("base_128.safetensors" if task == "queue" else "subject-receiver.safetensors")
        )
    else:
        p = (
            rerun
            / ".cache"
            / ("bytes/base_128.safetensors" if task == "queue" else "subjects/receiver.safetensors")
        )
    net = from_file(p)
    actual = fingerprint(net.state_dict())
    if actual != target["sha256"]:
        raise ValueError("The received checkpoint differs from the registered release")
    return net, actual


def prepare(text):
    data = text.encode("utf-8")
    if not 1 <= len(data) <= 94 or any(c in data for c in (0, 2, 10)):
        raise ValueError("Use 1–94 UTF-8 bytes and no reserved bytes")
    tokens = torch.zeros((1, 128), dtype=torch.int64)
    tokens[0, : len(data) + 2] = torch.tensor([2, *data, 10])
    return tokens, len(data) + 1


@torch.inference_mode()
def predict(fn, task, text):
    ids, t = prepare(text)
    if task == "queue":
        return LABELS[int(fn(ids)[0, t, 65:69].argmax())]
    if task != "subject":
        raise ValueError("Unknown task")
    prefix = bytearray()
    for j in range(12):
        token = int(fn(ids)[0, t + j].argmax())
        if token == 3:
            break
        prefix.append(token)
        ids[0, t + j + 1] = token
    return bytes(prefix)


class LiveReplies:
    """The fixture HTTP handler calls __getitem__ after validating each POST."""

    def __init__(self, fn, rows, task):
        self.net = fn
        self.task = task
        self.requests = {r["rid"]: r["text"] for r in rows}
        self.done = []

    def __getitem__(self, rid):
        answer = predict(self.net, self.task, self.requests[rid])
        self.done.append(rid)
        # For these registered test cases the prefixes are representable
        # in UTF-8. Refuse a lossy conversion if a future run differs.
        return answer if self.task == "queue" else answer.decode("utf8", errors="strict")


def serve(fn, task):
    rows = [r for r in messages() if r["split"] == "test"]
    service = LiveReplies(fn, rows, task)
    # First run live model inference inside the TLS fixture. No stored labels
    # or predictions are loaded by this function until after the last reply.
    if task == "queue":
        events, _ = replay(rows, service, https=True, timeout=120)
        decisions = [e.answer for e in events]
    else:
        decisions = []
        subjects.replay(
            rows, service, lambda e: decisions.append(e.response_prefix.hex()), https=True
        )
    if service.done != [r["rid"] for r in rows] or len(decisions) != 192:
        raise ValueError("A request did not cause exactly one live inference response")
    if task == "queue":
        with np.load(ROOT / "results/byte-decisions.npz", allow_pickle=False) as z:
            expected = z["base_128_letter"].tolist()
        data = (ROOT / "data/base.jsonl").read_bytes().splitlines()
        observed = {r["feature_key"]: r["answer"] for r in map(json.loads, data)}
        labels = [observed[r["rid"]] for r in rows]
    else:
        log = json.loads((ROOT / "results/subject-rollouts.json").read_text())
        if service.done != log["rid"]:
            raise ValueError("Wrong test order")
        expected, labels = log["prefix_hex"]["receiver"], log["prefix_hex"]["service"]
    return dict(
        transport="loopback HTTPS / TLS 1.3",
        requests=len(rows),
        matching_receiver=sum(x == y for x, y in zip(decisions, expected, strict=True)),
        matching_smollm3=sum(x == y for x, y in zip(decisions, labels, strict=True)),
        encoding="0..3" if task == "queue" else "hex, up to 12 bytes",
        decisions=decisions,
    )


def build(task, out, rerun=None, snapshot=None):
    settings()
    net, code = load_received(task, rerun, snapshot)
    out.mkdir(parents=True, exist_ok=False)
    example, _ = prepare("Where is my order")
    program = torch.export.export(net, (example,), strict=True)
    (out / "model.aten.txt").write_text(program.graph_module.code.rstrip() + "\n")
    path = (out / "receiver.pt2").resolve()
    aoti_compile_and_package(program, package_path=str(path))
    fp = digest(path)
    compiled = aoti_load_package(str(path), run_single_threaded=True)
    with torch.inference_mode():
        expected = net(example)
        actual = compiled(example)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
        maximum = (actual - expected).abs().max().item()
    report = serve(compiled, task)
    if digest(path) != fp or fingerprint(net.state_dict()) != code:
        raise RuntimeError("Package or source changed during execution")
    report.update(
        task=task,
        torch=str(torch.__version__),
        backend="CPU AOTInductor",
        input_shape=[1, 128],
        input_dtype="int64",
        output_shape=list(actual.shape),
        tensor_sha256=code,
        package_sha256=fp,
        package_bytes=path.stat().st_size,
        package_scope="Machine-specific local build. Binary excluded from the repository.",
        export_calls=sum(node.op == "call_function" for node in program.graph.nodes),
        max_logit_difference_on_example=maximum,
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Task                 ", task)
    print("Receiver digest      ", code)
    print("Local native package ", path)
    print("Package SHA-256      ", fp)
    print("Receiver agreement   ", report["matching_receiver"], "of", report["requests"])
    print("SmolLM3 agreement    ", report["matching_smollm3"], "of", report["requests"])
    if report["matching_receiver"] != report["requests"]:
        raise SystemExit(
            "A compiled choice differs from the published receiver. Inspect summary.json."
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("queue", "subject"), default="queue")
    parser.add_argument("--out", type=Path, help="New private directory (default under build/)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rerun", type=Path, help="Optional output of reproduce.py --whole")
    group.add_argument(
        "--snapshot",
        type=Path,
        help="A newly received safetensors file. The release digest must match.",
    )
    args = parser.parse_args()
    if args.out is None:
        base = ROOT / "build"
        base.mkdir(exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="native-", dir=base)) / args.task
    build(args.task, args.out, args.rerun, args.snapshot)
