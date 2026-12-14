"""Use a real compiler on a fixed, local tensor program, never on HTTP code.

Export records the ATen intermediate representation. torch.compile with
fullgraph=True and Inductor produces CPU kernels. The one-event update
is the Sherman-Morrison recursive solution of our ridge objective.
"""

import os

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fit import LAMBDA, ROOT, SIZES, digest, inputs, order_train, ordered_fit
from traffic import LABELS, replay


class Update(nn.Module):
    def forward(self, P, W, x, label):
        # x is already a unit vector, label is a centered one-hot vector.
        q = torch.mv(P, x)
        gain = q / (1.0 + torch.dot(x, q))
        residual = label - torch.mv(W, x)
        return P - torch.outer(gain, q), W + torch.outer(residual, gain)


class Score(nn.Module):
    def forward(self, W, X):
        scores = X @ W.T
        return scores, scores.argmax(dim=-1)


def compile_program(module, args, folder, name):
    ep = torch.export.export(module, args, strict=True)
    graph = str(ep).replace(str(ROOT), ".")
    cleaned = "\n".join(line.rstrip() for line in graph.splitlines())
    (folder / f"{name}.aten.txt").write_text(cleaned.rstrip() + "\n")
    tic = time.monotonic()
    f = torch.compile(ep.module(), backend="inductor", fullgraph=True, dynamic=False)
    trial = f(*args)
    elapsed = time.monotonic() - tic
    for actual, expected in zip(trial, module(*args), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1.0e-9, atol=1.0e-10)
    return f, elapsed


def run(data=ROOT / "data", out=ROOT / "results", https=True):
    torch.set_num_threads(1)
    rows, X, y, parts = inputs(data)
    order = order_train(parts["train"], 0)
    idx_by_key = {rows[i]["rid"]: i for i in order}
    x = torch.from_numpy(np.ascontiguousarray(X))
    centered = torch.eye(4, dtype=torch.float64) - 0.25
    P = torch.eye(x.shape[1], dtype=x.dtype) / LAMBDA
    W = torch.zeros(4, x.shape[1], dtype=x.dtype)
    Xtest = x[parts["test"]]
    out.mkdir(exist_ok=True, parents=True)
    update, tu = compile_program(
        Update(), (P, W, x[order[0]], centered[y[order[0]]]), out, "update"
    )
    score, ts = compile_program(Score(), (W, Xtest), out, "score")
    snapshots = {}
    times = []

    def on_event(evt):
        nonlocal P, W
        h = x[idx_by_key[evt.feature_key]]
        target = centered[evt.answer]
        tic = time.monotonic()
        P, W = update(P, W, h, target)
        times.append((time.monotonic() - tic) * 1e3)
        if evt.sequence + 1 in SIZES:
            snapshots[evt.sequence + 1] = W.clone()

    subset = [rows[i] for i in order]
    answers = {rows[i]["rid"]: LABELS[y[i]] for i in order}
    tic = time.monotonic()
    events, _ = replay(subset, answers, https=https, on_event=on_event)
    live = time.monotonic() - tic
    checks = []
    for n, w in snapshots.items():
        baseline = ordered_fit(X, y, order[:n])
        scores, pred = score(w, Xtest)
        raw = X[parts["test"]] @ baseline.T
        werr = float(np.abs(w.numpy() - baseline).max())
        serr = float(np.abs(scores.numpy() - raw).max())
        neq = int(np.count_nonzero(pred.numpy() != raw.argmax(1)))
        if werr > 1e-6 or serr > 1e-6 or neq:
            raise RuntimeError("compiler cross-check failed")
        checks.append(
            dict(
                events=n,
                max_weight_error=werr,
                max_score_error=serr,
                decision_mismatches=neq,
                test_decisions=len(pred),
                same_fp32_digest=digest(w.numpy()) == digest(baseline),
            )
        )
    summary = dict(
        backend="torch.compile / Inductor CPU",
        torch=torch.__version__,
        threads=1,
        stream="loopback HTTPS" if https else "in memory",
        observations=len(events),
        compile_seconds=[tu, ts],
        replay_seconds=live,
        update_p50_ms=float(np.quantile(times, 0.50)),
        update_p95_ms=float(np.quantile(times, 0.95)),
        comparisons=checks,
    )
    (out / "compiled.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory", action="store_true")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.data, a.results, https=not a.memory)
