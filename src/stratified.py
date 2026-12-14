"""Follow-up to the aggregate error monitor, after observing its blind spots.

Mix the original process (half of the budget) with one process per predicted
queue (each one eighth). The class is determined from the current input by
a fixed reference before the reply. For a class-specific component the
payoff is one on all other queues. Its bound requires Pr(error | past and
predicted queue)<=0.25 under stability, a stronger assumption. An incorrect
conditional model can create dramatic false-alarm rates. The replay uses new
orders of the SAME finite inputs, not independent field experiments.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from alarm import ALPHA, HORIZON, ORDERS, P0, P1, SWITCH, report
from evaluate import npz, savejson
from fit import ROOT, inputs, normalize, order_train, ordered_fit

ORDER_OFFSET = 1024


class QueueMonitor:
    """Return the log of a convex mixture of five e-processes."""

    def __init__(self):
        self.step = 0
        self.active = np.full(5, -np.inf)
        self.log_prior = np.log([0.5, 0.125, 0.125, 0.125, 0.125])
        self.hit = None

    def update(self, predicted, seen):
        if self.step >= HORIZON or predicted not in range(4) or seen not in range(4):
            raise ValueError("bad input or exhausted horizon")
        self.step += 1
        increment = math.log(P1 / P0 if predicted != seen else (1 - P1) / (1 - P0))
        self.active = np.logaddexp(self.active, 0)
        self.active[[0, predicted + 1]] += increment
        left = math.log(HORIZON - self.step) if self.step < HORIZON else -math.inf
        value = float(np.logaddexp.reduce(self.active + self.log_prior))
        e = float(np.logaddexp(left, value)) - math.log(HORIZON)
        if self.hit is None and e >= -math.log(ALPHA):
            self.hit = self.step
        return e


def simulate(predicted, seen):
    if predicted.shape != seen.shape or predicted.shape[1] != HORIZON:
        raise ValueError("shape")
    active = np.full((len(predicted), 5), -np.inf)
    prior = np.log([0.5, 0.125, 0.125, 0.125, 0.125])
    out = np.empty(predicted.shape, dtype=float)
    rows = np.arange(len(predicted))
    for t, (p, y) in enumerate(zip(predicted.T, seen.T, strict=True), start=1):
        pay = np.log(np.where(p == y, (1 - P1) / (1 - P0), P1 / P0))
        active = np.logaddexp(active, 0)
        active[:, 0] += pay
        active[rows, 1 + p] += pay
        v = np.logaddexp.reduce(active + prior, axis=1)
        left = math.log(HORIZON - t) if t < HORIZON else -math.inf
        out[:, t - 1] = np.logaddexp(left, v) - math.log(HORIZON)
    stream = QueueMonitor()
    np.testing.assert_allclose(
        out[0],
        [stream.update(a, b) for a, b in zip(predicted[0], seen[0], strict=True)],
        atol=1e-10,
    )
    return out


def result(v):
    alarm = v >= -math.log(ALPHA)
    first = np.where(alarm.any(1), alarm.argmax(1) + 1, 0)
    delay = first[first > SWITCH] - SWITCH
    return dict(
        before=int(((first > 0) & (first <= SWITCH)).sum()),
        later=int((first > SWITCH).sum()),
        no_cross=int((first == 0).sum()),
        lag_quantiles=np.quantile(delay, [0.05, 0.5, 0.95]) if len(delay) else [],
        example_log10_evidence=v[0] / math.log(10),
        first=first,
    )


def run(data=ROOT / "data", out=ROOT / "results"):
    _, x, y, p = inputs(data)
    alt = npz(out / "alternate_decisions.npz")["native_new"]
    z = normalize(npz(data / "independent.npz")["x"])
    regimes = {
        "fixed": y,
        "rename_all": (y + 1) % 4,
        "swap_AB": np.array([1, 0, 2, 3])[y],
        "prompt_codes": alt,
        "prompt_departments": (alt - 1) % 4,
    }
    r = dict(
        first_order=ORDER_OFFSET,
        orders=ORDERS,
        unchanged=SWITCH,
        p0=P0,
        p1=P1,
        alpha=ALPHA,
        runs={},
    )
    o = np.stack([order_train(p["train"], i + ORDER_OFFSET) for i in range(ORDERS)])
    for name, h in [("shared", x), ("independent", z)]:
        pred = (h @ ordered_fit(h, y, p["reference"]).T).argmax(1)[o]
        res = {}
        r[name + "_errors"] = [
            float((pred[pred == i] != y[o][pred == i]).mean()) if np.any(pred == i) else None
            for i in range(4)
        ]
        for scenario, stream in regimes.items():
            obs = y[o].copy()
            obs[:, SWITCH:] = stream[o[:, SWITCH:]]
            original = report(obs != pred)
            mixed = result(simulate(pred, obs))
            res[scenario] = dict(aggregate=original, mixture=mixed)
            print(
                name,
                scenario,
                "global",
                original["before"],
                original["later"],
                original["no_cross"],
                "mix",
                mixed["before"],
                mixed["later"],
                mixed["no_cross"],
                mixed["lag_quantiles"],
            )
        r["runs"][name] = res
    print(r["shared_errors"], r["independent_errors"])
    rng = np.random.default_rng(594813)
    hits = 0
    for _ in range(8):
        categories = rng.integers(0, 4, size=(1024, HORIZON))
        alarms = simulate(categories, (categories + (rng.random(categories.shape) < P0)) % 4)
        hits += int((alarms.max(1) >= -math.log(ALPHA)).sum())
    r["iid_check"] = dict(trials=8192, events=HORIZON, probability=P0, ever_crossed=hits)
    print(r["iid_check"])
    savejson(out / "stratified.json", r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.data, args.results)
