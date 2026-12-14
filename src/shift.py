"""Evaluate a second independent, task-prompted public encoder and a fresh holdout.

The internal comparison only needs local arrays. Passing both a pinned Bitext
CSV and an offline model root adds the second, disjoint 864-prompt evaluation.
No prompt from Bitext is used to select hyperparameters or to train any head.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate import bootstrap, cm_stats, interval, npz, savejson
from external import ALIGNED, HF, REV, SHA, sample
from fit import ROOT, inputs, normalize, ordered_fit
from messages import messages
from traffic import LABELS, replay


def fresh(path):
    prior = sample(path)
    banned = {r["text"].casefold().strip() for r in prior + messages()}
    old = set(banned)
    groups = defaultdict(set)
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["intent"]].add(row["instruction"])
    items = []
    for intent, group in sorted(groups.items()):
        ordering = sorted(
            group, key=lambda s: hashlib.sha256(("traffic-v2/" + s).encode()).digest()
        )
        chosen = 0
        for text in ordering:
            key = text.casefold().strip()
            if key in banned:
                continue
            banned.add(key)
            items.append(
                dict(
                    rid=hashlib.sha256(text.encode()).hexdigest()[:24],
                    intent=intent,
                    text=text,
                    audit=None,
                )
            )
            chosen += 1
            if chosen == 32:
                break
        assert chosen == 32
    assert not old.intersection({r["text"].casefold().strip() for r in items})
    assert len({r["rid"] for r in items}) == len(items) == 864
    return items


def estimates(y, pred, boot=None):
    report = {}
    for k, f in pred.items():
        r = cm_stats(y, f)
        if boot is not None:
            r["ci"] = boot(f == y)
            r["advantage_over_majority_ci"] = boot((f == y).astype(float) - (pred["fixed"] == y))
            r["advantage_over_mini_ci"] = boot((f == y).astype(float) - (pred["mini"] == y))
        report[k] = r
    return report


def heldout(path, model_root, heads, mode, out):
    from backbone import run as infer
    from independent import encode as mini
    from qwen import TAG
    from qwen import encode as qwen

    rows = fresh(path)
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        q = qwen(model_root / TAG, folder, samples=rows)
        mini(model_root / "all-MiniLM-L6-v2", folder, samples=rows)
        z = npz(folder / "independent.npz")["x"]
        infer(model_root / "SmolLM3-3B", 32, folder, 2, samples=rows)
        x = npz(folder / "features.npz")["h"]
        answers = npz(folder / "teacher.npz")
        assert np.array_equal(answers["w"], npz(out / "heads.npz")["native_ABCD"])
        truth = answers["logits"].argmax(1)
        checks = json.loads((folder / "model.json").read_text())["full_checks"]
    tls = {row["rid"]: LABELS[a] for row, a in zip(rows, truth, strict=True)}
    events, _ = replay(rows, tls, https=True)
    y = np.array([e.answer for e in events])
    assert np.array_equal(y, truth)
    features = dict(mini=z, qwen=q, shared=x)
    preds = {name: (normalize(a) @ heads[name].T).argmax(1) for name, a in features.items()}
    preds["fixed"] = np.full(len(rows), mode)
    idx = np.arange(len(rows)).reshape(27, 32)
    assert all(len({rows[i]["intent"] for i in ix}) == 1 for ix in idx)
    rng = np.random.default_rng(861777)
    draws = rng.integers(0, 27, size=(20000, 27))

    def boot(a):
        return interval(a[idx].mean(1)[draws].mean(1))

    aligned = np.array([r["intent"] in ALIGNED for r in rows])
    report = dict(
        source=HF,
        revision=REV,
        sha256=SHA,
        license="CDLA-Sharing-1.0",
        n=len(y),
        intents=27,
        per_intent=32,
        excluded_prior=432,
        bootstrap=20000,
        heldout="deterministic separate sample, no refit",
        transport="TLS 1.3 loopback",
        full_checks=checks,
        all=estimates(y, preds, boot),
    )
    for tag, sel in [("aligned", aligned), ("other", ~aligned)]:
        report[tag] = estimates(y[sel], {k: p[sel] for k, p in preds.items()})
    report["intent_matches"] = {
        key: [int((pr[i] == y[i]).sum()) for i in idx] for key, pr in preds.items()
    }
    savejson(out / "extra-holdout.json", report)
    print("Second independent holdout", {k: v["matches"] for k, v in report["all"].items()})
    return report


def run(data=ROOT / "data", out=ROOT / "results", path=None, model_root=None):
    rows, x, y, parts = inputs(data)
    train = parts["train"]
    q = npz(data / "qwen.npz")
    mini = npz(data / "independent.npz")
    assert q["rid"].tolist() == mini["rid"].tolist() == [r["rid"] for r in rows]
    feat = dict(shared=x, mini=normalize(mini["x"]), qwen=normalize(q["x"]))
    heads = {k: ordered_fit(h, y, train) for k, h in feat.items()}
    assert np.array_equal(heads["shared"], npz(out / "heads.npz")["fit_ABCD"])
    assert np.array_equal(heads["mini"], npz(out / "independent_heads.npz")["fit_ABCD"])
    mode = np.bincount(y[train]).argmax()
    predictions = {k: (a @ heads[k].T).argmax(1) for k, a in feat.items()}
    predictions["fixed"] = np.full(len(rows), mode)
    report = {}
    for split in ["test", "mixed"]:
        i = parts[split]
        report[split] = estimates(
            y[i], {k: a[i] for k, a in predictions.items()}, bootstrap(rows, i)
        )
        print(split, {k: v["matches"] for k, v in report[split].items()}, flush=True)
    savejson(out / "shift.json", report)
    np.savez_compressed(out / "independent-qwen.npz", head=heads["qwen"], pred=predictions["qwen"])
    if path is not None and model_root is not None:
        heldout(path, model_root, heads, mode, out)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--csv", type=Path)
    p.add_argument("--models", type=Path)
    a = p.parse_args()
    if (a.csv is None) != (a.models is None):
        p.error("Pass both --models and --csv for the new external holdout")
    run(a.data, a.results, a.csv, a.models)
