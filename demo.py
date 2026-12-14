"""Refit a local response model with the included data. Only NumPy is needed.

Use --https for a real loopback TLS replay, which also needs cryptography.
No external model downloads or network calls. Theta cache values are shown
only for an exact fingerprint match on this computer.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fit import SIZES, digest, events, normalize, order_train, ordered_fit
from messages import messages
from traffic import LABELS, replay


def cosine(a, b):
    return float(np.clip(normalize(a.ravel()) @ normalize(b.ravel()), -1, 1))


def run(
    basis="shared", n=512, stream="base", https=False, data=ROOT / "data", results=ROOT / "results"
):
    if basis not in ("shared", "independent", "qwen") or n not in SIZES:
        raise ValueError("basis or size")
    rows = messages()
    by_key = {r["rid"]: i for i, r in enumerate(rows)}

    def split(k):
        return np.array([i for i, r in enumerate(rows) if r["split"] == k])

    train, test = split("train"), split("test")
    picked = order_train(train, 0)[:n]
    source = events(data, stream)
    if [e.feature_key for e in source] != list(by_key):
        raise ValueError("feature keys")
    answers = {e.feature_key: LABELS[e.answer] for e in source}
    # Only selected training records cross the compiler boundary.
    ev, sizes = replay([rows[i] for i in picked], answers, https=https)
    if len(ev) != n or [by_key[e.feature_key] for e in ev] != list(picked):
        raise ValueError("replay order")
    cache, key = ("features.npz", "h") if basis == "shared" else (basis + ".npz", "x")
    with np.load(data / cache, allow_pickle=False) as features:
        if features["rid"].tolist() != list(by_key):
            raise ValueError("feature ordering")
        X = normalize(features[key])
    train_y = np.full(len(rows), -1)
    for e in ev:
        train_y[by_key[e.feature_key]] = e.answer
    head = ordered_fit(X, train_y, picked)
    pred = (X[test] @ head.T).argmax(1)
    # Held-out answers are accessed for scoring only after the solve.
    truth = np.array([source[i].answer for i in test])
    base = np.array([e.answer for e in events(data, "base")])[test]
    score = dict(
        basis=basis,
        transport="TLS 1.3 loopback" if https else "in memory",
        observed=n,
        stream=stream,
        shape=list(head.shape),
        held_out=len(test),
        matches_selected_stream=int((pred == truth).sum()),
        matches_original_service=int((pred == base).sum()),
        agreement=float(np.mean(pred == truth)),
    )
    if basis != "shared":
        label = "mini" if basis == "independent" else "qwen"
        score.update(
            weight_note=f"Independent {head.shape[1]}-D text features. The SmolLM3 weight coordinates are unavailable."
        )
        if (results / "text-theta.json").is_file() and n == 512:
            from text_space import identify

            key = label + ("_ABCD" if stream == "base" else "_BCDA")
            index = json.loads((results / "text-theta.json").read_text())
            score["local_head_sha256"] = identify(head)
            if score["local_head_sha256"] == index[key]["sha256"]:
                with np.load(results / "text-theta.npz", allow_pickle=False) as zz:
                    a, b = zz[key], zz[label + "_ABCD"]
                    score["recorded_theta_cosines_to_own_base"] = dict(
                        mean=cosine(a.astype(float).mean(0), b.astype(float).mean(0)),
                        ordered=cosine(a, b),
                    )
    else:
        code = "ABCD" if stream == "base" else "BCDA"
        name = f"s0_{n}_{code}"
        recorded = json.loads((results / "digests.json").read_text())
        current = digest(head)
        score.update(
            local_head_sha256=current,
            recorded_prefix_matches=current == recorded[name],
            equals_original_readout=current == recorded["native_ABCD"],
            equals_complete_local_head=current == recorded["fit_ABCD"],
        )
        with np.load(results / "heads.npz", allow_pickle=False) as w:
            score["raw_cosine_to_original"] = cosine(head, w["native_ABCD"])
        path = results / "latents.npz"
        if current == recorded[name] and path.is_file():
            with np.load(path, allow_pickle=False) as z:
                a, b = z[name], z["native_ABCD"]
                score["recorded_theta_cosines_to_original"] = dict(
                    mean=cosine(a.astype(float).mean(0), b.astype(float).mean(0)),
                    ordered=cosine(a, b),
                )
        else:
            score["theta_note"] = (
                "No exact cached embedding for this local fingerprint. Recompute to compare."
            )
    j = next((j for j in range(len(pred)) if pred[j] != truth[j]), 0)
    score["example"] = dict(
        input=rows[test[j]]["text"], predicted=LABELS[pred[j]], observed=LABELS[truth[j]]
    )
    return score


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis", choices=["shared", "independent", "qwen"], default="shared")
    p.add_argument("--events", type=int, choices=SIZES, default=512)
    p.add_argument("--stream", choices=["base", "rotate"], default="base")
    p.add_argument("--https", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.basis, a.events, a.stream, a.https), indent=2))
