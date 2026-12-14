"""Frozen prediction and evaluation rules for the unmodified file experiment.

NumPy only. Targets are aggregate bits/byte and percent next tokens correct.
Each model-size/step combination contributes one observation. The scientific
comparison is exact up to rounding on a fixed numerical stack.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .prefix import BUDGETS, FEATURES

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
SIZES = ("pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m")
TARGETS = ("bits_per_byte", "top1_pct")
PRIMARY = 128
SEEDS = (13, 89, 149, 499)


def scale(train, query):
    loc = train.mean(0)
    dev = train.std(0)
    good = dev > 1e-10
    safe = np.where(good, dev, 1.0)
    return (train - loc) / safe, np.clip((query - loc) / safe, -5, 5) * good


def ridge(x, y, z):
    a, b = scale(x, z)
    beta = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    return y.mean(0) + b @ beta


def perceptron(x, y, z, seed):
    """16 tanh units and two outputs. Full-batch Adam with L2 weight penalty."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    params = [
        rng.normal(0, 1 / np.sqrt(d), (d, 16)),
        np.zeros(16),
        rng.normal(0, 0.25, (16, y.shape[1])),
        np.zeros(y.shape[1]),
    ]
    m = [np.zeros_like(v) for v in params]
    v = [np.zeros_like(w) for w in params]
    for t in range(1, 251):
        w, b, c, e = params
        h = np.tanh(x @ w + b)
        r = (h @ c + e - y) / len(x)
        back = (r @ c.T) * (1 - h * h)
        grad = (x.T @ back + 0.003 * w, back.sum(0), h.T @ r + 0.003 * c, r.sum(0))
        for j, g in enumerate(grad):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            params[j] -= 0.01 * (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
    return np.tanh(z @ params[0] + params[1]) @ params[2] + params[3]


def neural(x, y, z):
    x, z = scale(x, z)
    center = y.mean(0)
    unit = np.maximum(y.std(0), 1e-9)
    target = (y - center) / unit
    preds = [perceptron(x, target, z, seed) for seed in SEEDS]
    return center + unit * np.mean(preds, axis=0)


def measure(record):
    loss = np.asarray(record["nll_bits"], float)
    hits = np.asarray(record["hits"], int)
    total = np.asarray(record["tokens"], int)
    if (
        loss.shape != (192,)
        or hits.shape != loss.shape
        or total.shape != loss.shape
        or (total <= 0).any()
        or (hits > total).any()
        or (hits < 0).any()
        or not np.isfinite(loss).all()
        or (loss < 0).any()
        or record["text_bytes"] <= 0
    ):
        raise ValueError("Malformed probe data")
    return [float(loss.sum() / record["text_bytes"]), float(100 * hits.sum() / total.sum())]


def masks(which, groups, grid):
    for group in np.unique(groups):
        for parity in (0, 1):
            diff = grid % 2 != parity
            query = (groups == group) & ~diff
            if which == "cross":
                train = (groups != group) & diff
            elif which == "within":
                train = (groups == group) & diff
            else:
                raise ValueError("Unknown split")
            if np.any(train & query) or not train.any() or not query.any():
                raise ValueError("Bad fold")
            yield train, query


def predict(train, targets, meta, test, testmeta, seed=8054):
    rng = np.random.default_rng(seed)
    return {
        "mean": np.broadcast_to(targets.mean(0), (len(test), targets.shape[-1])),
        "metadata": ridge(meta, targets, testmeta),
        "ridge": ridge(train, targets, test),
        "neural": neural(train, targets, test),
        "shuffled": neural(train, targets[rng.permutation(len(train))], test),
    }


def fields(record, budget):
    point = record["prefixes"][str(budget)]
    x = point["features"]
    meta = [
        np.log2(point["width"]),
        np.log2(record["bytes"]),
        float(point["dtype"] == "F32"),
        float(point["dtype"] == "BF16"),
    ]
    if len(x) != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Malformed prefix features")
    return x, meta


def rates(y, estimates, indices):
    rows = {}
    for name, values in estimates.items():
        err = np.abs(y[indices] - values[indices])
        rows[name] = dict(mae=err.mean(0).tolist(), worst=err.max(0).tolist())
    return rows


def score(records, budget, extract=fields):
    seen = [r for r in records if r["model"] in SIZES]
    new = [r for r in records if r["model"] not in SIZES]
    groups = np.asarray([r["model"] for r in seen])
    steps = np.asarray([r["step"] for r in seen])
    grid = np.searchsorted(np.unique(steps), steps)
    if len(set(zip(groups, steps, strict=True))) != 96 or len(seen) != 96 or len(set(steps)) != 24:
        raise ValueError("Expected the complete fixed panel")
    x, meta = map(np.asarray, zip(*(extract(r, budget) for r in seen), strict=True))
    y = np.array([measure(r) for r in seen])
    results = {}
    for split in ("cross", "within"):
        out = {}
        placed = np.zeros(len(y), int)
        for i, (train, test) in enumerate(masks(split, groups, grid)):
            p = predict(x[train], y[train], meta[train], x[test], meta[test], 8054 + i)
            for name, v in p.items():
                out.setdefault(name, np.zeros_like(y))[test] = v
            placed[test] += 1
        if not (placed == 1).all():
            raise ValueError("Incomplete or overlapping predictions")
        if split == "cross":
            # Intentionally privileged. Never used by the prediction path.
            out["other_sizes_same_step"] = np.array(
                [
                    y[(steps == s) & (groups != g)].mean(0)
                    for g, s in zip(groups, steps, strict=True)
                ]
            )
        masks_by_name = {
            "all": np.ones(len(y), bool),
            "late": steps >= 12000,
            **{size: groups == size for size in SIZES},
        }
        results[split] = {
            "scores": {name: rates(y, out, mask) for name, mask in masks_by_name.items()},
            "forecasts": {name: values.tolist() for name, values in out.items()},
        }
    if new:
        z, newmeta = map(np.asarray, zip(*(extract(r, budget) for r in new), strict=True))
        estimates = predict(x, y, meta, z, newmeta)
        results["external"] = {
            r["model"]: dict(
                observed=measure(r), **{n: v[i].tolist() for n, v in estimates.items()}
            )
            for i, r in enumerate(new)
        }
    return results


def read_records(path=EVIDENCE / "panel.jsonl"):
    return [json.loads(s) for s in path.read_text().splitlines()]


def analyze(records):
    return dict(
        metrics=list(TARGETS),
        cases=[dict(model=r["model"], step=r["step"], truth=measure(r)) for r in records],
        budgets={str(b): score(records, b) for b in BUDGETS},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=EVIDENCE / "panel.jsonl")
    p.add_argument("--out", type=Path, help="New filename for predictions and scores")
    a = p.parse_args()
    data = analyze(read_records(a.panel))
    for rows, b in data["budgets"].items():
        for split in ("cross", "within"):
            for key in ("all", "late"):
                block = b[split]["scores"][key]
                print(
                    rows, split, key, {k: np.round(v["mae"], 4).tolist() for k, v in block.items()}
                )
    if a.out:
        with a.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
