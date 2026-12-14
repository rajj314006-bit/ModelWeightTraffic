"""Exploratory set-valued predictions and a deterministic margin check.

The unit of calibration is one synthetic intent with four phrasings. The
hand-written splits are deliberately different. Empirical coverage is
reported. There is no asserted exchangeability or service-level guarantee.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from evaluate import npz, savejson
from fit import ROOT, inputs, normalize


def blocks(rows, idx):
    g = {}
    for i in idx:
        g.setdefault(rows[i]["intent"], []).append(i)
    if any(len(s) != 4 for s in g.values()):
        raise ValueError("incomplete block")
    return np.asarray(list(g.values()))


def candidate_sets(scores, observed, cal, alpha=0.10):
    # Nonconformity is the top score minus the candidate score.
    loss = scores.max(1, keepdims=True) - scores
    m = len(cal)
    k = math.ceil((m + 1) * (1 - alpha))
    values = loss[cal, observed[cal]].max(1)
    threshold = np.inf if k > m else float(np.sort(values)[k - 1])
    return loss <= threshold, dict(alpha=alpha, calibration_groups=m, k=k, threshold=threshold)


def evaluate_sets(selected, truth, groups):
    ix = groups.ravel()
    hit = selected[ix, truth[ix]]
    sizes = selected[ix].sum(1)
    keep = sizes == 1
    return dict(
        n=len(ix),
        singleton_count=int(keep.sum()),
        correct_if_singleton=int((hit & keep).sum()),
        abstain=int((~keep).sum()),
        covered=int(hit.sum()),
        mean_size=float(sizes.mean()),
        covered_intents=int(hit.reshape(-1, 4).all(1).sum()),
        intents=len(groups),
        size_histogram=np.bincount(sizes, minlength=5),
    )


def margin_check(x, w, u, reference, test):
    # A positive scalar and shared logit shift preserve top-1. Fit the
    # scalar only on the disjoint reference set, then use the triangle
    # inequality. This sufficient condition uses both heads on each probe.
    a = x @ (w.astype(float) - w.astype(float).mean(0)).T
    b = x @ (u.astype(float) - u.astype(float).mean(0)).T
    scale = float((a[reference] * b[reference]).sum() / (b[reference] ** 2).sum())
    if scale <= 0:
        scale = 1.0
    a = a[test]
    b = b[test] * scale
    ordered = np.sort(a, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    bound = 2 * np.abs(a - b).max(axis=1)
    certified = margin > bound
    matches = a.argmax(1) == b.argmax(1)
    assert (matches | ~certified).all()
    return dict(
        n=len(a),
        scale=scale,
        certified=int(certified.sum()),
        match=int(matches.sum()),
        incorrect_certificates=int((~matches & certified).sum()),
    )


def run(data=ROOT / "data", results=ROOT / "results"):
    rows, x, y, p = inputs(data)
    z = normalize(npz(data / "independent.npz")["x"])
    heads = npz(results / "heads.npz")
    independent = npz(results / "independent_heads.npz")
    scores = {"shared": x @ heads["fit_ABCD"].T, "independent": z @ independent["fit_ABCD"].T}
    result = {"prediction_sets": {}, "margin_checks": {}}
    groups = {k: blocks(rows, ix) for k, ix in p.items()}
    masks = {}
    for method, m in scores.items():
        selected, stats = candidate_sets(m, y, groups["reference"])
        for k in ("test", "mixed"):
            stats[k] = evaluate_sets(selected, y, groups[k])
        stats["service_mapping_rotated"] = evaluate_sets(selected, (y + 1) % 4, groups["test"])
        result["prediction_sets"][method] = stats
        masks[method] = selected.astype(np.uint8)
    check = {
        k: heads[k]
        for k in [
            "native_centered",
            "native_shifted",
            "native_scaled",
            "fit_ABCD",
            "native_BCDA",
            "s0_512_null",
        ]
    }
    if (results / "decoded.npz").is_file():
        check.update({"decoded_" + k: v for k, v in npz(results / "decoded.npz").items()})
    for k, w in check.items():
        result["margin_checks"][k] = margin_check(
            x, heads["native_ABCD"], w, p["reference"], p["test"]
        )
    savejson(results / "uncertainty.json", result)
    np.savez_compressed(results / "sets.npz", **masks)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    print(run(a.data, a.results))
