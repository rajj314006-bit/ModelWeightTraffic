"""Compile synthetic text and recorded hard replies without hidden vectors.

A reference publisher computes a separate batch solution. The receiver gets
its digest, the schema and admitted pairs. Test answers are accessed only
by the evaluator after the replay. No external weights are loaded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from traffic import LABELS, replay
from traffic_weights import Readout, Receiver, text_features, text_record, text_schema

SCHEMA = text_schema(list(LABELS))
ORDER = 20261213
CUTS = (8, 16, 32, 64, 128, 256, 512)


def fixture(name):
    f = ROOT / "data" / (name + ".jsonl")
    return list(map(json.loads, f.read_bytes().splitlines()))


def publisher(training, answers):
    design = np.array([SCHEMA.vector(text_features(r["text"])) for r in training])
    y = np.array([LABELS.index(answers[r["rid"]]) for r in training])
    lhs = design @ design.T + np.eye(len(training)) * SCHEMA.ridge
    b = np.linalg.solve(lhs, np.eye(4)[y] - 0.25)
    return Readout(SCHEMA, b.T @ design)


def observe(training, bank, answers, target, probes, dest, backend, https):
    receiver = Receiver(SCHEMA, backend, dest / "update.aten.txt")
    cuts = {}
    hits = []
    probe_id = {r["rid"] for r in probes}
    predictions = []

    def admit(ev):
        if ev.sequence != receiver.count or ev.feature_key in probe_id:
            raise ValueError("Unexpected sequence or split")
        rid = ev.feature_key
        data = dict(id=rid, text=bank[rid], answer=LABELS[ev.answer])
        state = receiver.admit(text_record(SCHEMA, data))
        if receiver.count in CUTS:
            cuts[receiver.count] = state
        if state.sha256 == target:
            hits.append(receiver.count)
            if len(hits) == 1:
                predictions.extend(decide(state, probes))

    if receiver.state.sha256 == target:
        raise ValueError("Unexpected zero reference")
    replay(training, answers, https=https, on_event=admit, timeout=120)
    return receiver, hits, cuts, predictions


def decide(state, probes):
    return [state.predict(text_features(row["text"]))["label"] for row in probes]


def main(out, backend, memory):
    out.mkdir(parents=True, exist_ok=False)
    rows = fixture("messages")
    labels = fixture("base")
    if [x["feature_key"] for x in labels] != [r["rid"] for r in rows]:
        raise ValueError("ID mismatch")
    selected = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    tr = [rows[i] for i in selected]
    tr_answers = {rows[i]["rid"]: LABELS[labels[i]["answer"]] for i in selected}
    test_rows = [rows[i] for i in test]
    approved = {r["rid"]: r["text"] for r in tr}
    target = publisher(tr, tr_answers)
    order = np.random.default_rng(ORDER).permutation(len(tr))
    receiver, hits, checkpoints, live = observe(
        [tr[i] for i in order],
        approved,
        tr_answers,
        target.sha256,
        test_rows,
        out,
        backend,
        not memory,
    )
    predictions = {str(n): decide(w, test_rows) for n, w in checkpoints.items()}
    truth = [LABELS[labels[i]["answer"]] for i in test]
    matches = {
        n: sum(u == v for u, v in zip(guesses, truth, strict=True))
        for n, guesses in predictions.items()
    }
    state = receiver.state
    report = dict(
        schema=SCHEMA.to_dict(),
        backend=backend,
        transport="memory" if memory else "loopback TLS 1.3",
        observations=receiver.count,
        states_checked=receiver.count + 1,
        order=ORDER,
        reference_sha256=target.sha256,
        receiver_sha256=state.sha256,
        byte_equal=target.encode() == state.encode(),
        hits=hits,
        test_ids=[r["rid"] for r in test_rows],
        matches=matches,
        decisions=predictions,
        on_hit=live,
        evaluated=len(test),
    )
    (out / "final.twhead").write_bytes(state.encode())
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in (
        "backend",
        "transport",
        "observations",
        "receiver_sha256",
        "hits",
        "matches",
        "evaluated",
    ):
        print(f"{k:18s}", report[k])
    if not report["byte_equal"] or hits != [512] or live != predictions["512"]:
        raise SystemExit("The numerical replay differs on this host. Inspect result.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", choices=("numpy", "inductor"), default="numpy")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    main(args.out, args.backend, args.memory)
