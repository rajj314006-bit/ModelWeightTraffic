"""Predict each HTTP reply from the current request and earlier pairs only.

Every run has one fixed 512-request order. On the changed replay, at the
257th request, the server starts renaming each queue A->B->C->D->A. The
forecasters do not get a change signal. Evaluate a 64-request lookback,
all previous pairs, and a direct policy baseline using a separate 128-pair
reference head. Also run a stationary control with the exact same requests.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from evaluate import npz, savejson
from fit import LAMBDA, POLICIES, ROOT, events, inputs, normalize, order_train, ordered_fit

W = 64
SEGMENTS = {"steady": (64, 256), "transition": (256, 320), "later": (320, 512)}


def causal_predictions(x, order, series, ref, check=True):
    # The strict lower triangle ensures that the current and future
    # responses are excluded even though the replay is vectorized.
    D = len(order)
    h = x[order]
    gram = h @ h.T
    sys = gram + LAMBDA * np.eye(D)
    L = np.linalg.cholesky(sys)
    Y = np.eye(4)[series] - 0.25
    before = np.tril(L, -1) @ solve_triangular(L, Y, lower=True)
    idx = np.arange(D - W)[:, None] + np.arange(W)[None, :]
    targets = np.arange(W, D)
    cross = gram[targets[:, None], idx]
    recent_matrix = sys[idx[:, :, None], idx[:, None, :]]
    recent = np.einsum("bi,bij->bj", cross, np.linalg.solve(recent_matrix, Y[idx]))
    if check:
        for t in [W, 107, 255, 256, 319, D - 1]:
            for a, pred in [(0, before[t]), (t - W, recent[t - W])]:
                direct = gram[t, a:t] @ np.linalg.solve(sys[a:t, a:t], Y[a:t])
                np.testing.assert_allclose(pred, direct, rtol=1e-9, atol=1e-9)
    # A cheap alternative when the only possible changes are permutations.
    # Count matches to the 24 mappings on the previous W events. No tie
    # advantage beyond using deterministic alphabetical order.
    mappings = np.array([[ord(t) - 65 for t in code] for code in POLICIES])
    ref_pred = (h @ ref.T).argmax(1)
    correct = (mappings[:, ref_pred] == series[None, :]).astype(int)
    sums = np.pad(correct.cumsum(1), ((0, 0), (1, 0)))
    matches = sums[:, W:D] - sums[:, : D - W]
    chosen = matches.argmax(0)
    pred_map = mappings[chosen, ref_pred[W:]]
    return {
        "cumulative": before[W:].argmax(1),
        "recent": recent.argmax(1),
        "frozen": ref_pred[W:],
        "remap": pred_map,
    }, chosen


def run(data=ROOT / "data", results=ROOT / "results", orders=32):
    rows, x, y, p = inputs(data)
    rotated = np.asarray([e.answer for e in events(data, "rotate")])
    ind = npz(data / "independent.npz")
    assert ind["rid"].tolist() == [r["rid"] for r in rows]
    z = normalize(ind["x"])
    feats = {"shared": x, "independent": z}
    refs = {k: ordered_fit(h, y, p["reference"]) for k, h in feats.items()}
    lines = []
    first = {}
    for trial in range(orders):
        order = order_train(p["train"], trial)
        for setting in ["stationary", "switch"]:
            target = y[order].copy()
            if setting == "switch":
                target[256:] = rotated[order[256:]]
            for rep, feat in feats.items():
                outputs, chosen = causal_predictions(
                    feat, order, target, refs[rep], check=trial == 0
                )
                if trial == 0:
                    first[setting + "_" + rep] = dict(
                        truth=target[W:], pred=outputs, map_index=chosen, input_index=order[W:]
                    )
                for method, pr in outputs.items():
                    good = pr == target[W:]
                    item = dict(trial=trial, setting=setting, basis=rep, method=method)
                    for key, (start, end) in SEGMENTS.items():
                        item[key] = int(good[start - W : end - W].sum())
                    lines.append(item)
    summary = []
    for setting in ("stationary", "switch"):
        for rep in feats:
            for method in ("frozen", "cumulative", "recent", "remap"):
                found = [
                    s
                    for s in lines
                    if (s["setting"], s["basis"], s["method"]) == (setting, rep, method)
                ]
                r = dict(setting=setting, basis=rep, method=method)
                for key, (a, b) in SEGMENTS.items():
                    v = np.array([s[key] for s in found])
                    r[key] = dict(
                        matches=found[0][key],
                        n=b - a,
                        median=np.median(v) / (b - a),
                        p05=np.quantile(v, 0.05) / (b - a),
                        p95=np.quantile(v, 0.95) / (b - a),
                    )
                summary.append(r)
    report = dict(window=W, orders=orders, segments=SEGMENTS, policies=POLICIES, summary=summary)
    savejson(results / "forecast.json", report)
    savejson(results / "forecast_runs.json", dict(example=first, scores=lines))
    for r in summary:
        print(
            r["setting"],
            r["basis"],
            r["method"],
            [round(float(r[k]["median"]), 3) for k in SEGMENTS],
        )
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.data, a.results)
