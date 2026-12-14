"""Identify a registered code mapping and check whether to abstain.

Two distinct privileges are deliberately kept separate. The neural rankings
use shared features plus a disjoint 128-ticket reference. A consistency check
can additionally use the *original service answers on the same requests*,
as might be available in a controlled regression test. Never use that answer
bank to fit the query head or to evaluate on a new request.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import npz, savejson
from fit import (
    POLICIES,
    ROOT,
    SEED,
    SIZES,
    digest,
    events,
    inputs,
    normalize,
    order_train,
    ordered_fit,
)
from traffic import LABELS, replay

MAPS = np.array([[LABELS.index(c) for c in k] for k in POLICIES])
CONTROLS = ["prompt", "switch", "shuffled"]


class Consistency:
    """Finite hypothesis set under a fixed bound on total disagreements."""

    def __init__(self, budget=0):
        if type(budget) is not int or budget < 0:
            raise ValueError("mismatch budget")
        self.budget = budget
        self.n = 0
        self.errors = np.zeros(len(POLICIES), dtype=np.int32)
        self.first_unique = None
        self.first_empty = None

    @property
    def remaining(self):
        return [s for s, v in zip(POLICIES, self.errors, strict=True) if v <= self.budget]

    def observe(self, control, answer):
        if any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer))
            or v not in range(4)
            for v in (control, answer)
        ):
            raise ValueError("unknown code")
        self.n += 1
        self.errors += MAPS[:, control] != answer
        count = int((self.errors <= self.budget).sum())
        if count == 1 and self.first_unique is None:
            self.first_unique = self.n
        if count == 0 and self.first_empty is None:
            self.first_empty = self.n

    def report(self):
        return dict(
            paired_baseline_required=True,
            budget=self.budget,
            observations=self.n,
            compatible=self.remaining,
            first_unique=self.first_unique,
            first_empty=self.first_empty,
            min_disagreements=int(self.errors.min()),
        )


def rank(query, bank):
    """Cosine within one aligned vector space. Keep top two for inspection."""
    candidates = np.asarray([bank[k].ravel() for k in POLICIES], dtype=float)
    sim = np.clip(normalize(candidates) @ normalize(query.ravel()), -1, 1)
    a, b = (-sim).argsort(kind="stable")[:2]
    return dict(
        best=POLICIES[a], second=POLICIES[b], top=float(sim[a]), margin=float(sim[a] - sim[b])
    )


def alternate(data, rows):
    extra = events(data / "alternate", "base")
    if [r["rid"] for r in rows] != [e.feature_key for e in extra]:
        raise ValueError("alternate order")
    return np.asarray([e.answer for e in extra])


def fixture(y, other, order, kind):
    if kind in POLICIES:
        return MAPS[POLICIES.index(kind)][y[order]]
    if kind == "prompt":
        return other[order]
    if kind == "shuffled":
        return np.random.default_rng(SEED + len(order)).permutation(y[order])
    if kind == "switch":
        ans = y[order].copy()
        ans[256:] = (ans[256:] + 1) % 4
        return ans
    raise ValueError("unknown fixture")


def z_for_query(w, results, theta_path=None):
    if theta_path is not None:
        from encode import encode, load

        return encode(load(theta_path, 4), w)["z"], "Fresh Theta-3B forward pass"
    index = json.loads((results / "digests.json").read_text())
    key = next((k for k, h in index.items() if h == digest(w)), None)
    if key and (results / "latents.npz").is_file():
        with np.load(results / "latents.npz", allow_pickle=False) as z:
            if key in z:
                return z[key], "Recorded latent for exact query digest"
    return None, "No exact cached latent for this observation. No Theta score given."


def evaluate_mapping(
    answers, base_signatures, order, x, ref, test, qwen, results, budget=0, theta_path=None
):
    """Fit and rank before any held-out service answers are passed to scoring."""
    y = np.full(len(x), -1)
    y[order] = answers
    w = ordered_fit(x, y, order)
    with np.load(results / "heads.npz", allow_pickle=False) as archive:
        weights = {m: archive["ref_" + m] for m in POLICIES}
        target = archive["fit_ABCD"]
    signature = Consistency(budget)
    for err, answer in zip(base_signatures, answers, strict=True):
        signature.observe(err, answer)
    z, note = z_for_query(w, results, theta_path)
    ranked = {"weights": rank(w, weights)}
    if z is not None:
        with np.load(results / "latents.npz", allow_pickle=False) as archive:
            bank = {m: archive["ref_" + m].astype(float) for m in POLICIES}
        ranked["theta_mean"] = rank(
            z.astype(float).mean(0), {m: v.mean(0) for m, v in bank.items()}
        )
        ranked["theta_ordered"] = rank(z.astype(float), bank)
    xref = x[ref]

    def profile(h):
        return xref @ (h.astype(float) - h.astype(float).mean(0)).T

    ranked["centered_scores"] = rank(profile(w), {m: profile(v) for m, v in weights.items()})
    preds = dict(fitted=(x[test] @ w.T).argmax(1))
    for k, v in ranked.items():
        preds[k] = (x[test] @ weights[v["best"]].T).argmax(1)
    possible = signature.remaining
    if len(possible) == 1:
        idx = POLICIES.index(possible[0])
        preds["paired_original_shared"] = (x[test] @ weights[possible[0]].T).argmax(1)
        preds["paired_original_qwen"] = MAPS[idx][qwen]
    return dict(
        observed=len(order),
        readout_sha256=digest(w),
        exact_original_local_head=digest(w) == digest(target),
        theta_source=note,
        closest_in_forced_catalog=ranked,
        extra_paired_check=signature.report(),
        with_paired_check=possible[0] if len(possible) == 1 else "abstain",
    ), preds


def run(
    data=ROOT / "data",
    results=ROOT / "results",
    kind="BCDA",
    n=512,
    https=True,
    budget=0,
    theta_path=None,
    trial=0,
):
    if not 1 <= n <= 512 or trial < 0:
        raise ValueError("size or order")
    rows, x, y, sp = inputs(data)
    other = alternate(data, rows)
    picked = order_train(sp["train"], trial)[:n]
    service = fixture(y, other, picked, kind)
    replies = {rows[i]["rid"]: LABELS[v] for i, v in zip(picked, service, strict=True)}
    observations, _ = replay([rows[i] for i in picked], replies, https=https)
    assert [e.feature_key for e in observations] == [rows[i]["rid"] for i in picked]
    received = np.asarray([e.answer for e in observations])
    q = npz(data / "qwen.npz")
    assert q["rid"].tolist() == [r["rid"] for r in rows]
    qx = normalize(q["x"])
    ref, test = sp["reference"], sp["test"]
    qref = ordered_fit(qx[ref], y[ref], np.arange(len(ref)))
    qbase = (qx[test] @ qref.T).argmax(1)
    out, pred = evaluate_mapping(
        received, y[picked], picked, x, ref, test, qbase, results, budget, theta_path
    )
    out.update(
        transport="loopback TLS 1.3" if https else "in memory",
        setting=kind,
        trial=trial,
        scope="Known code policies for one service. No proof of model identity.",
    )
    # Separate scoring phase. The targets are never available to the learner.
    if kind != "shuffled":
        if kind == "switch":
            # Assume the next request uses whichever policy is now active.
            truth = (y[test] + int(n >= 256)) % 4
        else:
            truth = fixture(y, other, test, kind)
        out.update(
            probes=len(test),
            held_out_matches={k: int((a == truth).sum()) for k, a in pred.items()},
            first_probe=dict(
                text=rows[test[0]]["text"],
                actual=LABELS[truth[0]],
                predictions={k: LABELS[v[0]] for k, v in pred.items()},
            ),
        )
    else:
        out["scope"] = "No generalizing policy was used in this shuffled control. Skip prediction."
    return out


def survey(data=ROOT / "data", results=ROOT / "results"):
    """Simulated paired regression checks across 256 deterministic orders."""
    rows, x, y, sp = inputs(data)
    other = alternate(data, rows)
    tr = sp["train"]
    summaries = {}
    for key in ["BCDA", *CONTROLS]:
        report = []
        for offset in range(2048, 2304):
            order = order_train(tr, offset)
            vals = fixture(y, other, order, key)
            loss = (MAPS[:, y[order]] != vals).cumsum(1)
            counts = (loss == 0).sum(0)
            first_unique = np.flatnonzero(counts == 1) + 1
            first_zero = np.flatnonzero(counts == 0) + 1
            if key in POLICIES:
                # For four symbols, the first three different inputs force
                # the remaining output by elimination.
                first_three = np.sort(np.unique(y[order], return_index=True)[1])[2] + 1
                assert first_unique[0] == first_three and not len(first_zero)
            report.append(
                dict(
                    offset=offset,
                    first_unique=int(first_unique[0]) if len(first_unique) else 0,
                    first_empty=int(first_zero[0]) if len(first_zero) else 0,
                    survivors=counts[np.asarray(SIZES) - 1].tolist(),
                )
            )

        def quantiles(field, records):
            a = [r[field] for r in records if r[field]]
            return np.quantile(a, [0.05, 0.5, 0.95]).tolist() if a else []

        summaries[key] = dict(
            ever_unique=sum(r["first_unique"] > 0 for r in report),
            rejected=sum(r["first_empty"] > 0 for r in report),
            unique_quantiles=quantiles("first_unique", report),
            rejected_quantiles=quantiles("first_empty", report),
            unique_at_size=(np.array([r["survivors"] for r in report]) == 1).sum(0),
            trials=report,
        )
        print(
            key,
            summaries[key]["ever_unique"],
            summaries[key]["rejected"],
            summaries[key]["unique_quantiles"],
            summaries[key]["rejected_quantiles"],
        )
    a = {"sizes": SIZES, "trials": 256, "budget": 0, "summary": summaries}
    savejson(results / "paired-catalog.json", a)
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    survey(a.data, a.results)
