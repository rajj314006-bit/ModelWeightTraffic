"""Compare a fixed policy library to held-out heads and behavior.

No fitting on the 192 test responses. Similarities over centered score profiles
use only reference input features. All 24 permutations are dependent variants
of four queue codes. There is no claim of identifying distinct LLMs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from evaluate import cosine, npz, savejson
from fit import NTRAJ, POLICIES, ROOT, SELECT, SIZES, digest, inputs, normalize

METHODS = ("mean", "ordered", "contrast", "raw", "raw_contrast", "profile")


def features(w, z, probes):
    if w.shape != (4, 2048) or z.shape != (32, 128):
        raise ValueError("incompatible head or window")
    w = np.asarray(w, dtype="float64")
    z = np.asarray(z, dtype="float64")
    rows = z.reshape(4, 8, 128)
    v = w - w.mean(0)
    # Preserve order within each aligned tensor. Across-row centering is
    # evaluated separately, not assumed to impose a latent symmetry.
    a = {
        "mean": z.mean(0),
        "ordered": z,
        "contrast": rows - rows.mean(0),
        "raw": w,
        "raw_contrast": v,
        "profile": probes @ v.T,
    }
    return {k: normalize(v.ravel()) for k, v in a.items()}


def similarity(f, g):
    return {m: float(np.clip(f[m] @ g[m], -1, 1)) for m in METHODS}


def library(f, out_pred, y, tag):
    """Closed-set selection. Native or independent reference library."""
    bank = [tag + "_" + p for p in POLICIES]
    queries = ["fit_" + p for p in POLICIES]
    result = {}
    for m in METHODS:
        target = np.stack([f[k][m] for k in bank])
        query = np.stack([f[k][m] for k in queries])
        sims = np.clip(query @ target.T, -1, 1)
        best = sims.argmax(1)
        ndx = np.arange(len(bank))
        true = sims[ndx, ndx]
        rank = 1 + (sims > true[:, None]).sum(1)
        margins = np.sort(sims, axis=1)[:, -1] - np.sort(sims, axis=1)[:, -2]
        fidelity = []
        for i, p in enumerate(POLICIES):
            mapped = np.array(["ABCD".index(a) for a in p])[y]
            fidelity.append(float(np.mean(out_pred[bank[best[i]]] == mapped)))
        result[m] = dict(
            correct=int((best == ndx).sum()),
            n=len(bank),
            best=[POLICIES[i] for i in best],
            ranks=rank,
            mrr=float((1.0 / rank).mean()),
            median_margin=float(np.median(margins)),
            min_margin=float(margins.min()),
            behavior=float(np.mean(fidelity)),
            similarities=sims,
        )
    return result


def softmax(a):
    b = np.exp(a - a.max(axis=-1, keepdims=True))
    return b / b.sum(axis=-1, keepdims=True)


def summarize(heads, zz, decoded, data, include_library=True):
    rows, x, y, p = inputs(data)
    original = npz(data / "features.npz")["h"].astype(float)
    test, reference = p["test"], p["reference"]
    H = x[test]
    yt = y[test]
    keys = sorted(set(heads) & set(zz))
    f = {k: features(heads[k], zz[k], x[reference]) for k in keys}
    pred = {k: (H @ heads[k].T).argmax(1) for k in keys}
    truth = "native_ABCD"
    if truth not in keys:
        raise ValueError("missing native reference")
    assert (pred[truth] == yt).all()
    ties = {}
    for k, wd in decoded.items():
        if k not in f:
            continue
        yp = (H @ wd.T).argmax(1)
        ties[k] = dict(
            cosine=cosine(heads[k], wd),
            relative_l2=float(np.linalg.norm(heads[k] - wd) / np.linalg.norm(heads[k])),
            compared_to_input=int((yp == pred[k]).sum()),
            compared_to_service=int((yp == yt).sum()),
            intended=int(sum(rows[i]["audit"] == "ABCD"[t] for i, t in zip(test, yp, strict=True))),
            n=len(yt),
        )
    cases = []
    for a, b in [
        ("native_ABCD", "fit_ABCD"),
        ("native_ABCD", "native_centered"),
        ("native_ABCD", "native_shifted"),
        ("native_ABCD", "native_scaled"),
        ("native_ABCD", "native_BCDA"),
        ("native_ABCD", "native_BACD"),
        ("fit_ABCD", "fit_BCDA"),
        ("ref_ABCD", "ref_BCDA"),
        ("fit_ABCD", "ref_ABCD"),
        ("fit_ABCD", "ref_BCDA"),
        ("fit_ABCD", "s0_512_null"),
    ]:
        if a not in f or b not in f:
            continue
        g = similarity(f[a], f[b])
        record = dict(
            left=a,
            right=b,
            **g,
            matches=int((pred[a] == pred[b]).sum()),
            n=len(test),
            equal_digest=digest(heads[a]) == digest(heads[b]),
        )
        if a.startswith("native_") and b.startswith("native_"):
            pa = softmax(original[test] @ heads[a].T)
            pb = softmax(original[test] @ heads[b].T)
            record["max_prob_delta"] = float(np.abs(pa - pb).max())
        cases.append(record)
    sims = {}
    for k in keys:
        sims[k] = dict(
            agreement=int((pred[k] == yt).sum()), native=similarity(f[k], f["native_ABCD"])
        )
        for ref in ["ref_ABCD", "fit_ABCD", "ref_BCDA", "native_BCDA"]:
            if ref in f:
                sims[k][ref] = similarity(f[k], f[ref])
    report = dict(n=len(keys), n_test=len(yt), decode=ties, pairs=cases, comparisons=sims)
    if not include_library:
        return report
    report["library"] = {tag: library(f, pred, yt, tag) for tag in ["ref", "native"]}
    # Distinct candidates from the four nested training orders. The final
    # complete-data checkpoint repeats across orders. Count each digest once.
    matched = []
    seen = set()
    for trial in range(NTRAJ):
        for n in SIZES:
            row = [f"s{trial}_{n}_{policy}" for policy in (*SELECT, "null")]
            key = digest(heads[row[0]])
            if key in seen:
                continue
            seen.add(key)
            matched.append(row)
    detail = {}
    for ref in ["native", "ref_ABCD"]:
        detail[ref] = {}
        for m in METHODS:
            table = np.array([[sims[k][ref][m] for k in row] for row in matched])
            agreement = np.array(
                [[sims[k]["agreement"] for k in row] for row in matched], dtype=float
            )
            detail[ref][m] = dict(
                num_orders=len(table),
                target_better_than_swap=int((table[:, 0] > table[:, 1]).sum()),
                target_better_than_rotate=int((table[:, 0] > table[:, 2]).sum()),
                target_better_than_shuffle=int((table[:, 0] > table[:, 3]).sum()),
                target_beats_all=int((table[:, 0] > table[:, 1:].max(1)).sum()),
                rho=float(spearmanr(table.ravel(), agreement.ravel()).statistic),
                target_only_rho=float(spearmanr(table[:, 0], agreement[:, 0]).statistic),
            )
    report["matched"] = detail
    # Descriptive stress test only. Null simulations preserve global label
    # counts. They are NOT calibrated false-positive rates for real networks.
    nulls = [f"null_{i:02d}" for i in range(24)]
    margins = {}
    for m in METHODS:
        lib = np.stack([f["ref_" + k][m] for k in POLICIES])
        null_scores = np.array([(lib @ f[k][m]).max() for k in nulls])
        known_scores = np.array([(lib @ f["fit_" + c][m]).max() for c in POLICIES])
        margins[m] = dict(
            max_null=null_scores.max(),
            min_known=known_scores.min(),
            known_above_max_null=int(sum(known_scores > null_scores.max())),
            max_nulls=null_scores,
            max_knowns=known_scores,
        )
    report["shuffled_stress"] = margins
    return report


def run(data=ROOT / "data", results=ROOT / "results"):
    z = npz(results / "latents.npz")
    w = npz(results / "heads.npz")
    dec = npz(results / "decoded.npz")
    if set(z) != set(w):
        raise ValueError("finish all encodings before full analysis")
    report = summarize(w, z, dec, data)
    savejson(results / "space.json", report)
    for tag, block in report["library"].items():
        print(tag, {k: v["correct"] for k, v in block.items()})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.data, a.results)
