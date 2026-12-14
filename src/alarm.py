"""Exploratory alert on errors from a fixed reference, with a finite horizon.

At time t let M_t=1 if the observed answer differs from the reference. The
hypothetical null bounds Pr(M_t=1 | past) by p0 for every step. Each possible
change time s receives 1/H of an initial unit. It stays constant until s, then
multiplies by p1/p0 on mistakes and (1-p1)/(1-p0) otherwise. For p1>p0 each
component is a nonnegative supermartingale under that null. Ville's inequality
bounds the chance of crossing 1/alpha by alpha. The conditional bound is an
assumption. Neither aggregate test accuracy nor a small replay count proves it.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from evaluate import npz, savejson
from fit import ROOT, inputs, normalize, order_train, ordered_fit

HORIZON, ORDERS, SWITCH = 512, 256, 256
P0, P1, ALPHA = 0.25, 0.75, 0.01


class Monitor:
    """Consumes exactly one match indicator per admitted event."""

    def __init__(self, horizon=HORIZON, p0=P0, p1=P1, alpha=ALPHA):
        if not (type(horizon) is int and horizon >= 1 and 0 < p0 < p1 < 1 and 0 < alpha < 1):
            raise ValueError("bad alert parameters")
        self.h = horizon
        self.payoff = np.log([(1 - p1) / (1 - p0), p1 / p0])
        self.limit = -math.log(alpha)
        self.step = 0
        self.active = -math.inf
        self.crossed = None

    def observe(self, mistake):
        if self.step >= self.h or mistake not in (0, 1):
            raise ValueError("invalid observation or horizon exhausted")
        self.step += 1
        self.active = np.logaddexp(0, self.active) + self.payoff[int(mistake)]
        inactive = math.log(self.h - self.step) if self.h > self.step else -math.inf
        evidence = float(np.logaddexp(inactive, self.active)) - math.log(self.h)
        if evidence >= self.limit and self.crossed is None:
            self.crossed = self.step
        return evidence


def simulate(errors):
    # Same recurrence as Monitor for many trials, one column at a time.
    if errors.ndim != 2 or errors.shape[1] != HORIZON or errors.dtype != bool:
        raise ValueError("invalid experiment")
    out = np.empty(errors.shape, dtype=float)
    active = np.full(len(errors), -np.inf)
    for t, wrong in enumerate(errors.T, start=1):
        payoff = np.where(wrong, P1 / P0, (1 - P1) / (1 - P0))
        active = np.logaddexp(0, active) + np.log(payoff)
        inactive = math.log(HORIZON - t) if t < HORIZON else -np.inf
        out[:, t - 1] = np.logaddexp(inactive, active) - math.log(HORIZON)
    single = Monitor()
    np.testing.assert_allclose(out[0], [single.observe(k) for k in errors[0]], atol=1e-12)
    return out


def report(errors, change=SWITCH):
    log_e = simulate(errors)
    alarm = log_e >= -math.log(ALPHA)
    first = np.where(alarm.any(1), alarm.argmax(1) + 1, 0)
    delay = first[first > change] - change
    return dict(
        pre_error=errors[:, :change].mean(),
        post_error=errors[:, change:].mean(),
        before=int(((first > 0) & (first <= change)).sum()),
        later=int((first > change).sum()),
        no_cross=int((first == 0).sum()),
        lag_quantiles=np.quantile(delay, [0.05, 0.5, 0.95]) if len(delay) else [],
        example_log10_evidence=log_e[0] / math.log(10),
        first=first,
    )


def run(data=ROOT / "data", out=ROOT / "results"):
    rows, h, y, p = inputs(data)
    z = normalize(npz(data / "independent.npz")["x"])
    alt = npz(out / "alternate_decisions.npz")["native_new"]
    regimes = {
        "fixed": y,
        "rename_all": (y + 1) % 4,
        "swap_AB": np.array([1, 0, 2, 3])[y],
        "prompt_codes": alt,
        "prompt_departments": (alt - 1) % 4,
    }
    orders = np.stack([order_train(p["train"], k) for k in range(ORDERS)])
    summary = dict(
        horizon=HORIZON,
        orders=ORDERS,
        unchanged=SWITCH,
        p0=P0,
        p1=P1,
        alpha=ALPHA,
        calibration_n=len(p["reference"]),
        runs={},
    )
    baseline = y[orders]
    for name, x in [("shared", h), ("independent", z)]:
        ref = ordered_fit(x, y, p["reference"])
        pred = (x @ ref.T).argmax(1)[orders]
        tests = {}
        for key, series in regimes.items():
            observed = baseline.copy()
            observed[:, SWITCH:] = series[orders[:, SWITCH:]]
            row = report(observed != pred)
            tests[key] = row
            print(
                name,
                key,
                "%.3f -> %.3f" % (row["pre_error"], row["post_error"]),
                row["before"],
                row["later"],
                row["no_cross"],
                row["lag_quantiles"],
            )
        summary["runs"][name] = tests
    # Independent, exactly specified Bernoulli reference null. Calculate
    # 8192 trials in chunks to bound memory. This simulation checks code only.
    rng = np.random.default_rng(91331)
    flags = 0
    for _ in range(8):
        v = rng.random((1024, HORIZON)) < P0
        flags += int((simulate(v).max(1) >= -math.log(ALPHA)).sum())
    summary["iid_check"] = dict(trials=8192, events=HORIZON, p=P0, ever_crossed=flags)
    print(summary["iid_check"])
    savejson(out / "alarm.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    a = parser.parse_args()
    run(a.data, a.results)
