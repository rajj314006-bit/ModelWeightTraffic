"""Watch a registered local service for a change in its four queue codes.

The fixture sets a switch point, unknown to the observer. Both monitors use
a fixed 128-example reference. Every forecast is made from the request alone
before obtaining its response. A crossing is evidence for review under the
assumptions in src/alarm.py and src/stratified.py. It proves no weight change.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from alarm import HORIZON, Monitor
from evaluate import npz
from fit import events, normalize, order_train, ordered_fit
from messages import messages
from stratified import QueueMonitor
from traffic import LABELS, PATH, Compiler, loopback, request, response

METHODS = ("fixed", "rotate", "swap", "prompt", "aligned-prompt")
BASIS = {"shared": ("features", "h"), "mini": ("independent", "x"), "qwen": ("qwen", "x")}


def run(basis="shared", change="swap", at=257, trial=1024, https=True, data=ROOT / "data"):
    if basis not in BASIS or change not in METHODS or not 1 <= at <= HORIZON or trial < 0:
        raise ValueError("invalid scenario")
    rows = messages()
    source = events(data, "base")
    assert [e.feature_key for e in source] == [r["rid"] for r in rows]
    y = np.asarray([e.answer for e in source])
    ref = np.asarray([i for i, r in enumerate(rows) if r["split"] == "reference"])
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    order = order_train(train, trial)
    if change == "fixed":
        stream = y
    elif change == "rotate":
        stream = (y + 1) % 4
    elif change == "swap":
        stream = np.asarray([1, 0, 2, 3])[y]
    else:
        extra = events(data / "alternate", "base")
        assert [e.feature_key for e in extra] == [r["rid"] for r in rows]
        stream = np.asarray([e.answer for e in extra])
        if change == "aligned-prompt":
            stream = (stream - 1) % 4
    # Only the fixture has the simulated change point or the new policy.
    served = {rows[i]["rid"]: LABELS[y[i] if t < at else stream[i]] for t, i in enumerate(order, 1)}
    subset = [rows[i] for i in order]
    filename, key = BASIS[basis]
    features = npz(data / (filename + ".npz"))
    assert features["rid"].tolist() == [r["rid"] for r in rows]
    x = normalize(features[key])
    w = ordered_fit(x, y, ref)
    compiler = Compiler((r["rid"], r["text"]) for r in subset)
    aggregate = Monitor()
    stratified = QueueMonitor()
    outcomes = []
    session = loopback(subset, served) if https else contextlib.nullcontext(None)
    with session as conn:
        for i in order:
            rid = rows[i]["rid"]
            pred = int(np.argmax(w @ x[i]))
            body = request(rows[i])
            if conn is not None:
                conn.request("POST", PATH, body=body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                event = compiler.lower(
                    "POST", PATH, r.status, r.getheader("Content-Type"), body, r.read(1025)
                )
            else:
                event = compiler.lower(
                    "POST", PATH, 200, "application/json", body, response(rid, served[rid])
                )
            aggregate.observe(pred != event.answer)
            stratified.update(pred, event.answer)
            outcomes.append(int(pred == event.answer))

    def observe(t):
        return dict(
            first_cross=t,
            replies_to_alarm=t - at + 1 if change != "fixed" and t and t >= at else None,
            premature=bool(t and (t < at or change == "fixed")),
        )

    return dict(
        transport="loopback TLS 1.3" if https else "in memory",
        basis=basis,
        order=trial,
        reference_pairs=len(ref),
        observations=len(outcomes),
        fixture=change,
        first_changed_policy_event=at if change != "fixed" else None,
        reference_matches=sum(outcomes),
        aggregate=observe(aggregate.crossed),
        by_class_mixture=observe(stratified.hit),
        scope="A review signal only. No model identification.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis", choices=list(BASIS), default="shared")
    p.add_argument("--change", choices=METHODS, default="swap")
    p.add_argument("--at", type=int, default=257, help="First event under the new policy, 1 to 512")
    p.add_argument("--trial", type=int, default=1024, help="Order seed offset")
    p.add_argument("--memory", action="store_true", help="No sockets")
    a = p.parse_args()
    print(json.dumps(run(a.basis, a.change, a.at, a.trial, not a.memory), indent=2))
