"""Optional independent test on Bitext. Requires a local pinned CSV.

Read only the instruction and intent columns. Never fit or tune on these
data. No external examples or content are included in the lab bundle.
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

from evaluate import cm_stats, npz, savejson
from fit import ROOT, inputs, normalize
from messages import messages
from traffic import LABELS, replay
from uncertainty import blocks, candidate_sets

REV = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
HF = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
FILE = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
SHA = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
ALIGNED = {
    "check_invoice",
    "get_invoice",
    "check_payment_methods",
    "payment_issue",
    "delivery_options",
    "delivery_period",
    "change_shipping_address",
    "set_up_shipping_address",
    "track_order",
    "get_refund",
    "track_refund",
    "check_refund_policy",
}


def sample(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("unrecognized CSV")
    groups = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["intent"]].add(row["instruction"])
    banned = {r["text"].casefold().strip() for r in messages()}
    chosen = []
    for intent, options in sorted(groups.items()):
        # A deterministic ranking, fixed before looking at model decisions.
        order = sorted(
            options, key=lambda s: hashlib.sha256(("support-holdout-v1/" + s).encode()).digest()
        )
        n = 0
        for text in order:
            key = text.casefold().strip()
            if key in banned:
                continue
            banned.add(key)
            chosen.append(
                dict(
                    text=text,
                    intent=intent,
                    rid=hashlib.sha256(text.encode()).hexdigest()[:24],
                    audit=None,
                )
            )
            n += 1
            if n == 16:
                break
        assert n == 16
    assert len(chosen) == 432 and len(groups) == 27 and ALIGNED.issubset(groups)
    return chosen


def run(path, root, results=ROOT / "results"):
    from backbone import run as infer
    from independent import encode as independent

    rows = sample(path)
    print(
        "Scoring",
        len(rows),
        "held-out prompts from",
        len(set(r["intent"] for r in rows)),
        "intents.",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        independent(root / "all-MiniLM-L6-v2", tmp, samples=rows)
        infer(root / "SmolLM3-3B", 32, tmp, 2, samples=rows)
        truth = npz(tmp / "teacher.npz")
        x = normalize(npz(tmp / "features.npz")["h"])
        z = normalize(npz(tmp / "independent.npz")["x"])
        full_checks = json.loads((tmp / "model.json").read_text())["full_checks"]
    answers = {r["rid"]: LABELS[t] for r, t in zip(rows, truth["logits"].argmax(1), strict=True)}
    ev, _ = replay(rows, answers, https=True)
    ya = np.array([e.answer for e in ev])
    fixtures, shared, y, parts = inputs()
    other = normalize(npz(ROOT / "data/independent.npz")["x"])
    original = npz(results / "heads.npz")
    assert np.array_equal(original["native_ABCD"], truth["w"])
    ws = original["fit_ABCD"]
    wi = npz(results / "independent_heads.npz")["fit_ABCD"]
    cal = blocks(fixtures, parts["reference"])
    sub = np.array([r["intent"] in ALIGNED for r in rows])
    mode = np.bincount(y[parts["train"]]).argmax()
    stats = dict(
        source=HF,
        filename=FILE,
        revision=REV,
        sha256=SHA,
        license="CDLA-Sharing-1.0",
        full_checks=full_checks,
        aligned_intents=sorted(ALIGNED),
        prompts=len(rows),
        intents=27,
        per_intent=16,
        transport="TLSv1.3 loopback",
        no_refit=True,
        methods={},
    )
    for method, scores, base in [
        ("shared", x @ ws.T, shared @ ws.T),
        ("independent", z @ wi.T, other @ wi.T),
        ("fixed_majority", np.eye(4)[np.full(len(x), mode)], None),
    ]:
        pred = scores.argmax(1)
        if base is not None:
            _, params = candidate_sets(base, y, cal)
            mask = scores.max(1, keepdims=True) - scores <= params["threshold"]
        rec = {}
        for name, idx in [
            ("all", np.arange(len(rows))),
            ("aligned", np.flatnonzero(sub)),
            ("other", np.flatnonzero(~sub)),
        ]:
            m = cm_stats(ya[idx], pred[idx])
            if base is not None:
                single = mask[idx].sum(1) == 1
                m.update(
                    singleton_count=single.sum(),
                    correct_singletons=(single & (pred[idx] == ya[idx])).sum(),
                    covered=mask[idx, ya[idx]].sum(),
                )
            rec[name] = m
        rec["per_intent"] = {}
        for intent in sorted({r["intent"] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r["intent"] == intent]
            rec["per_intent"][intent] = int(np.sum(pred[ix] == ya[ix]))
        print(method, {k: q["matches"] for k, q in rec.items() if k != "per_intent"}, flush=True)
        stats["methods"][method] = rec
    savejson(results / "external.json", stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.csv, a.models, a.results)
