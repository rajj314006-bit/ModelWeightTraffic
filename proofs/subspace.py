"""Exact finite-data obstruction and a constructive ambiguity witness.

Requires Python and NumPy only. This audit intentionally uses the TEST inputs
and the known native rows to construct a counterexample, never a predictor
to be scored as a learned model. The primary run checks a stored matrix.
Use --write-to with a new directory to independently reconstruct the witness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = 65521
N = 512
T = 192
SCALE = 25
WEIGHT_SCALE = 39


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(data):
    rows = [json.loads(line) for line in (data / "messages.jsonl").read_bytes().splitlines()]
    ids = [r["rid"] for r in rows]
    require(len(ids) == len(set(ids)) == 896, "invalid request set")
    ix = [i for part in ("train", "test") for i, r in enumerate(rows) if r["split"] == part]
    require(sum(r["split"] == "train" for r in rows) == N and len(ix) == N + T, "split")
    with np.load(data / "features.npz", allow_pickle=False) as src:
        require(src["rid"].tolist() == ids, "feature order")
        x = src["h"][ix].astype(np.float64)
    with np.load(data / "teacher.npz", allow_pickle=False) as src:
        require(src["rid"].tolist() == ids, "label order")
        w = src["w"].astype(np.float64)
        y = src["logits"][ix].argmax(1)
    require(x.shape == (704, 2048) and w.shape == (4, 2048), "matrix dimensions")
    return x, w, y


def scaled(a, k):
    """Return exact signed integers. Multiplication by a power of two is exact here."""
    v = np.ldexp(a.astype(np.float64), k)
    require(np.isfinite(v).all() and np.max(np.abs(v)) < 2**52, "scale bound")
    z = v.astype(np.int64)
    require(np.array_equal(v, z), "power-of-two scaling failed")
    return z


def residue(block):
    """Integer determinant modulo P using ordinary row elimination.

    All entries are first reduced to [0,P). The only products are two
    residues at a time. int64 has ample room since P**2 < 2**32.
    """
    require(
        block.ndim == 2 and block.shape[0] == block.shape[1] and block.dtype == np.int64,
        "square integer block",
    )
    b = block % P
    det = 1
    for i in range(len(b)):
        nonzero = np.flatnonzero(b[i:, i])
        if not len(nonzero):
            return 0
        j = i + int(nonzero[0])
        if j != i:
            b[[i, j]] = b[[j, i]]
            det = -det
        v = int(b[i, i])
        det = det * v % P
        factor = b[i + 1 :, i] * pow(v, -1, P) % P
        b[i + 1 :, i + 1 :] = (b[i + 1 :, i + 1 :] - np.outer(factor, b[i, i + 1 :])) % P
        b[i + 1 :, i] = 0
    return det


def certificate(x, w):
    require(all(P % k for k in range(2, math.isqrt(P) + 1)), "modulus must be prime")
    # Differences taken *after* the stored values become exact integers.
    table = scaled(x, SCALE)
    rows = scaled(w, SCALE)
    a = np.vstack([table[:N], rows[:3] - rows[3], table[N:]])[:, : N + 3 + T]
    value = residue(a)
    require(value != 0, "the selected minor does not establish independence")
    return dict(
        matrix="training features, W_A-W_D, W_B-W_D, W_C-W_D, test features",
        order="within each split preserve data/messages.jsonl order",
        initial_columns=a.shape[1],
        scale_power=SCALE,
        prime=P,
        determinant_mod_prime=value,
        matrix_i64le_sha256=hashlib.sha256(a.astype("<i8").tobytes(order="C")).hexdigest(),
    )


def construct(x, w):
    """Change all test winners through a single fixed matrix, keeping train scores."""
    native = x @ w.T
    residual = np.zeros_like(native)
    residual[N:] = np.roll(native[N:], 1, axis=1) - native[N:]
    delta, _, rank, _ = np.linalg.lstsq(x, residual, rcond=None)
    require(rank == N + T, "least-squares rank")
    return np.ascontiguousarray(w + delta.T, dtype="<f4")


def projection(x, w, y):
    """Numerical description only. The rank proof and integer decisions stand alone."""
    q, _ = np.linalg.qr(x[:N].T, mode="reduced")
    centered = w - w.mean(0)
    projected = (centered @ q) @ q.T
    inaccessible = np.linalg.norm(centered - projected) / np.linalg.norm(centered)
    pred = (x @ projected.T).argmax(1)
    return dict(
        centered_relative_residual=float(inaccessible),
        best_centered_cosine=float(np.linalg.norm(projected) / np.linalg.norm(centered)),
        projected_train_agreement=int((pred[:N] == y[:N]).sum()),
        projected_test_agreement=int((pred[N:] == y[N:]).sum()),
    )


def exact_scores(x, w, v, y):
    """Prove all choices of the two stored weight sets using arbitrary-size integers."""
    require(v.shape == w.shape and v.dtype == np.dtype("<f4"), "FP32 witness")
    native = scaled(w, WEIGHT_SCALE).tolist()
    candidate = scaled(v, WEIGHT_SCALE).tolist()
    same = [0, 0]
    errors = [0, 0]
    smallest = None
    for i, h in enumerate(scaled(x, SCALE)):
        # Python integers here, not fixed-width integer matrix multiplication.
        values = h.tolist()
        old = [sum(map(operator.mul, values, row)) for row in native]
        new = [sum(map(operator.mul, values, row)) for row in candidate]
        label = int(y[i])
        require(old.index(max(old)) == label, "reference differs from recorded service")
        for scores in [old, new]:
            ordered = sorted(scores)
            gap = ordered[-1] - ordered[-2]
            require(gap > 0, "ambiguous class")
            smallest = gap if smallest is None else min(smallest, gap)
        test = int(i >= N)
        winner = new.index(max(new))
        require(winner == (label + test) % 4, "counterexample failed")
        same[test] += int(winner == label)
        expected = (old[-1:] + old[:-1]) if test else old
        errors[test] = max(
            errors[test], max(abs(a - b) for a, b in zip(expected, new, strict=True))
        )
    return dict(
        fixed_matrix_f32le_sha256=hashlib.sha256(v.tobytes(order="C")).hexdigest(),
        training_agreement=same[0],
        test_agreement=same[1],
        comparison="raw dot products. All three integer numerators use denominator 2^64",
        denominator_power=SCALE + WEIGHT_SCALE,
        minimum_gap_numerator=str(smallest),
        maximum_train_error_numerator=str(errors[0]),
        maximum_rotated_test_error_numerator=str(errors[1]),
    )


def run(data, write_to=None):
    x, w, y = load(data)
    cert = certificate(x, w)
    if write_to is None:
        stored = json.loads((ROOT / "results/subspace.json").read_bytes())
        with np.load(ROOT / "results/subspace.npz", allow_pickle=False) as a:
            v = a["counterexample"]
    else:
        v = construct(x, w)
    exact = exact_scores(x, w, v, y)
    descriptive = projection(x, w, y)
    metrics = dict(
        certificate=cert,
        witness=exact,
        projection=descriptive,
        scope="Post-hoc identification counterexample with access to every evaluation input and the known native rows. No fitting score or generalization claim.",
    )
    if write_to is None:
        require(cert == stored["certificate"], "minor record")
        require(exact == stored["witness"], "integer predictions")
        for k, val in descriptive.items():
            require(
                math.isclose(val, stored["projection"][k], abs_tol=1e-10, rel_tol=1e-10),
                "numerical projection",
            )
    else:
        write_to.mkdir(exist_ok=False, parents=True)
        np.savez_compressed(write_to / "subspace.npz", counterexample=v)
        (write_to / "subspace.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n"
        )
    print("PASS  707 x 707 exact minor, determinant mod", P, "=", cert["determinant_mod_prime"])
    print("PASS  one alternate readout agrees on 512/512 training labels and 0/192 test labels")
    print(
        "      native centered norm outside the training span",
        f"{descriptive['centered_relative_residual']:.4%}",
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--write-to", type=Path, help="Rebuild in a new directory instead of verifying")
    args = p.parse_args()
    run(args.data, args.write_to)
