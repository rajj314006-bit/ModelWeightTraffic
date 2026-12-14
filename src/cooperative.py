"""Follow-up with a cooperating service that intentionally shares four logits.

Synthetic loopback only. Both label-only and score-based learners have
privileged access to the same final hidden vectors. The target is the
minimum-norm interpolant of the recorded centered scores. The native rows
are never used by the publisher or the online receiver.
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from fit import ROOT, digest
from messages import messages
from traffic import LABELS, SCORE_PATH, body_request, loopback, parse, request, score_response


def center(scores):
    return scores - scores.mean(axis=-1, keepdims=True)


def lower(registry, at, q, r, status=200, mime="application/json"):
    if status != 200 or mime != "application/json" or not 0 <= at < len(registry):
        raise ValueError("Unregistered response")
    rec = registry[at]
    rid = body_request(q, {rec["rid"]: rec["text"]})
    reply = parse(r, {"id", *LABELS})
    if reply["id"] != rid:
        raise ValueError("Unpaired score record")
    values = np.asarray([float(reply[k]) for k in LABELS], dtype=float)
    if not np.isfinite(values).all() or np.abs(values).max() > np.finfo(np.float32).max:
        raise ValueError("Nonfinite or out-of-range score")
    if not np.array_equal(values, values.astype("<f4").astype(float)):
        raise ValueError("Expected an exact decimal round trip of FP32 values")
    return values


def publish(x, logits):
    # The batch reference uses an SVD solve on the training split alone.
    solution, _, rank, _ = np.linalg.lstsq(x, center(logits), rcond=None)
    if rank != len(x):
        raise ValueError("The training features must be linearly independent")
    return np.ascontiguousarray(solution.T, dtype="<f4")


class Interpolator:
    """Three paired comparisons share an orthonormal feature basis.

    Row zero sees the centered scores. Row one uses only the class index.
    Row two is a scaling control. No test example or target enters the update.
    """

    def __init__(self, count, width):
        self.q = np.empty((count, width), dtype=float)
        self.weights = np.zeros((3, 4, width), dtype=float)
        self.count = 0

    def admit(self, x, observed):
        if self.count >= len(self.q) or x.shape != (self.q.shape[1],) or observed.shape != (4,):
            raise ValueError("Unexpected observation shape")
        if not np.isfinite(x).all() or not np.isfinite(observed).all():
            raise ValueError("Nonfinite input")
        q = self.q[: self.count]
        residual = x.copy()
        # Project twice to reduce floating-point drift on nearly parallel rows.
        for _ in range(2):
            residual -= q.T @ (q @ residual)
        norm = np.linalg.norm(residual)
        if not np.isfinite(norm) or norm <= 1e-10:
            raise ValueError(
                "Dependent feature. Interpolation would be underdetermined or inconsistent."
            )
        basis = residual / norm
        gain = basis / float(basis @ x)
        scores = center(observed)
        hard = np.eye(4)[observed.argmax()] - 0.25
        correction = np.stack((scores, hard, 2 * scores)) - self.weights @ x
        updated = self.weights + correction[:, :, None] * gain[None, None, :]
        if not np.isfinite(updated).all():
            raise ValueError("Invalid update")
        self.q[self.count] = basis
        self.weights = updated
        self.count += 1
        return updated.astype("<f4")


def replay(rows, features, replies, target, https=True):
    learner = Interpolator(len(rows), features.shape[1])
    history = [[digest(w)] for w in learner.weights]
    session = (
        loopback(rows, replies, endpoint=SCORE_PATH, timeout=120)
        if https
        else contextlib.nullcontext(None)
    )
    with session as conn:
        for i, row in enumerate(rows):
            q = request(row)
            if conn is None:
                r = score_response(row["rid"], replies[row["rid"]])
                status, mime = 200, "application/json"
            else:
                conn.request(
                    "POST", SCORE_PATH, body=q, headers={"Content-Type": "application/json"}
                )
                result = conn.getresponse()
                status, mime = result.status, result.getheader("Content-Type")
                r = result.read(1025)
            scores = lower(rows, learner.count, q, r, status, mime)
            models = learner.admit(features[i], scores)
            for path, w in zip(history, models, strict=True):
                path.append(digest(w))
    if learner.count != len(rows):
        raise ValueError("Missing pairs")
    # A full trajectory permits enumeration of every match.
    hits = [[i for i, v in enumerate(trace) if v == target] for trace in history]
    return learner.weights.astype("<f4"), history, hits


def run(data, results, https=True, theta=None):
    rows = messages()
    ids = [r["rid"] for r in rows]
    tr = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    if len(tr) != 512:
        raise ValueError("Unexpected fixture")
    with np.load(data / "features.npz", allow_pickle=False) as source:
        if source["rid"].tolist() != ids:
            raise ValueError("Feature order")
        x = source["h"].astype(float)
    with np.load(data / "teacher.npz", allow_pickle=False) as source:
        if source["rid"].tolist() != ids:
            raise ValueError("Service order")
        train = source["logits"][tr].astype(float)
    ref = publish(x[tr], train)
    key = digest(ref)
    replies = {ids[j]: scores.tolist() for j, scores in zip(tr, train, strict=True)}
    models, history, hits = replay([rows[i] for i in tr], x[tr], replies, key, https)
    # Test outcomes and original rows are available to the evaluator only.
    with np.load(data / "teacher.npz", allow_pickle=False) as source:
        labels = source["logits"].argmax(1)
        native = source["w"].astype(float)
    trial_names = ("scores", "winner", "doubled")
    values = {"target": ref}
    report = dict(
        scope="Post-hoc. The endpoint shares scores. All three arms use recorded, privileged hidden states.",
        transport="loopback HTTPS / TLS 1.3" if https else "in-process simulation",
        response="Request ID plus four FP32 logits as round-trippable decimal strings",
        pairs=len(tr),
        checks_per_head=len(tr) + 1,
        registration=key,
        native=digest(native),
        native_centered=digest(center(native)),
        exact_target_bytes=models[0].tobytes() == ref.tobytes(),
        max_input_score_roundoff=float(np.max(np.abs(x[tr] @ native.T - train))),
        maximum_centered_training_error=float(
            np.abs(x[tr] @ models[0].astype(float).T - center(train)).max()
        ),
        arms={},
    )
    for arm, w, trace, steps in zip(trial_names, models, history, hits, strict=True):
        pred = (x @ w.T).argmax(1)
        counts = {}
        for part in ["train", "reference", "test", "mixed"]:
            ix = [i for i, r in enumerate(rows) if r["split"] == part]
            counts[part] = dict(matches=int((labels[ix] == pred[ix]).sum()), total=len(ix))
        values[arm] = w
        report["arms"][arm] = dict(
            sha256=digest(w),
            hit_steps=steps,
            counts=counts,
            history_sha256=hashlib.sha256(b"".join(bytes.fromhex(a) for a in trace)).hexdigest(),
        )
        print(arm, steps, counts["test"], flush=True)
    results.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(results / "cooperative.npz", **values, trajectories=np.asarray(history))
    if theta is not None:
        sys.path.insert(0, str(ROOT))
        from traffic_weights.theta import verify

        verify(theta)
        from encode import encode, load

        result = encode(load(theta, 2), models[0], decode=True, blank_template=True)
        np.savez_compressed(results / "cooperative-theta.npz", **result)
        print("Fresh Theta encoding", result["digest"], result["z"].shape)
        test = [i for i, r in enumerate(rows) if r["split"] == "test"]
        original = (x[test] @ models[0].T).argmax(1)
        decoded = (x[test] @ result["decoded"].T).argmax(1)
        report["theta"] = dict(
            revision=result["revision"],
            model_sha256=result["digest"],
            decoder_template="All zeros, with the original name, dtype and shape",
            decoded_sha256=digest(result["decoded"]),
            latent_shape=list(result["z"].shape),
            matching_input=int((decoded == original).sum()),
            matching_service=int((decoded == labels[test]).sum()),
            test_count=len(test),
        )
        print("Theta reconstruction", report["theta"])
    (results / "cooperative.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--theta", type=Path, help="Optional pinned local Theta folder")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    run(a.data, a.out, not a.memory, a.theta)
