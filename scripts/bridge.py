"""Replay the measured 512-pair fixture through the reusable Receiver.

The batch solver, compiled research update and general package use independent
implementations of the same objective. The package's full state hash binds
additional schema metadata. We also compute the original lab tensor hash
for a direct comparison of the matrix bytes.
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from fit import LAMBDA, SEED, SIZES, digest, events, order_train
from messages import messages
from traffic import LABELS, replay
from traffic_weights import Receiver, Schema, paired_event


def run(out: Path, backend="numpy", https=True):
    if out.exists():
        raise ValueError("Choose a new output directory")
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data"
    results = ROOT / "results"
    rows = messages()
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    order = order_train(train, 0)
    index = {r["rid"]: i for i, r in enumerate(rows)}
    source = events(data, "base")
    with np.load(data / "features.npz", allow_pickle=False) as z:
        assert z["rid"].tolist() == list(index)
        raw = z["h"]
    assert [v.feature_key for v in source] == list(index)
    answers = {rows[i]["rid"]: LABELS[source[i].answer] for i in order}
    messages_in_order = [rows[i] for i in order]
    config = Schema("smollm3-shop-prompt-v1", 2048, tuple(LABELS), LAMBDA)
    learner = Receiver(config, backend, out / "update.aten.txt")
    chosen = {}

    def consume(e):
        i = index[e.feature_key]
        assert i in train and i == order[learner.count]
        q = {"id": e.feature_key, "features": raw[i].tolist()}
        r = {"id": e.feature_key, "answer": LABELS[e.answer]}
        candidate = learner.admit(paired_event(q, r))
        if learner.count in SIZES:
            chosen[learner.count] = candidate

    replay(messages_in_order, answers, https=https, on_event=consume, timeout=120)
    # Read the independent batch solutions and the true test answers only now.
    truth = np.asarray([source[i].answer for i in test])
    x = np.array([config.vector(raw[i].tolist()) for i in test])
    check = []
    with np.load(results / "heads.npz", allow_pickle=False) as heads:
        for n, h in chosen.items():
            reference = heads["s0_" + str(n) + "_ABCD"]
            pred = np.array([LABELS.index(h.predict(raw[i].tolist())["label"]) for i in test])
            same = int((pred == (x @ reference.T).argmax(-1)).sum())
            check.append(
                dict(
                    events=n,
                    readout_sha256=h.sha256,
                    tensor_sha256=digest(h.weights),
                    tensor_digest_matches=digest(reference) == digest(h.weights),
                    different_fp32_values=int(
                        np.count_nonzero(reference.view("<u4") != h.weights.view("<u4"))
                    ),
                    same_as_batch=same,
                    matches_service=int((pred == truth).sum()),
                )
            )
    (out / "final.twhead").write_bytes(learner.state.encode())
    summary = dict(
        backend=backend,
        transport="TLS 1.3 loopback" if https else "in memory",
        seed=SEED,
        observed=learner.count,
        test=len(test),
        schema=config.to_dict(),
        checkpoints=check,
    )
    (out / "bridge.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if len(check) != len(SIZES) or any(
        r["same_as_batch"] != len(test) or r["different_fp32_values"] for r in check
    ):
        raise SystemExit(
            "The implementations produced different weights or decisions. Inspect bridge.json."
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--backend", choices=["inductor", "numpy"], default="numpy")
    p.add_argument("--memory", action="store_true")
    a = p.parse_args()
    run(a.out, a.backend, not a.memory)
