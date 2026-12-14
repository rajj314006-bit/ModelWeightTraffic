"""Audit range coverage, negative controls, timings and rerun decisions.

Offline, NumPy only. Does not authenticate a server or repeat inference.
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import schedule
from .estimate import EVIDENCE, SIZES, read_records
from .prefix import sha
from .stages import file
from .wire import canonical


def identity(items):
    return sha(json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode())


def check(condition, code):
    if not condition:
        raise ValueError(code)


def receipt(spec, trial, case, ids):
    """Check the transcript against the requested intervals and prior benchmark."""
    schedule.validate(spec, ids)
    check(
        trial["schedule_sha256"] == sha(canonical(spec))
        and spec["model"] == trial["model"] == case["model"]
        and spec["step"] == case["step"]
        and spec["bytes"] == case["bytes"]
        and trial["mode"] in ("HTTPS-206", "local")
        and trial["threads"] > 0,
        "Bad schedule binding",
    )
    check(
        identity([ids["start"], ids["natural"]]) == case["token_sha256"]
        and len(ids["routing"]) == len(ids["natural"]) == 192
        and len(set(ids["choices"])) == 4,
        "Wrong probe set",
    )
    elapsed = 0
    count = 0
    for i, (r, label) in enumerate(zip(trial["stages"], schedule.SECTIONS, strict=True), 1):
        spans = [p for p in spec["ranges"] if p["stage"] == i]
        amount = sum(p["end"] - p["start"] for p in spans)
        count += amount
        check(
            r["stage"] == label
            and r["requests"] == len(spans)
            and r["received"] == amount
            and r["cumulative"] == count
            and elapsed <= r["started"] < r["received_at"] < r["result_at"]
            and math.isfinite(r["result_at"]),
            "Inconsistent transfer chronology",
        )
        elapsed = r["result_at"]
    early, middle, full = trial["stages"]
    check(
        spec["bytes"] == count
        and spec["sha256"] == full["file_sha256"] == case["sha256"]
        and early["negative_controls"] == ["absent_input", "absent_output", "early_full_softmax"],
        "Unverified completion or missing controls",
    )
    check(
        early["choices"] == full["choices"]
        and len(early["choices"]) == trial["choices_equal"] == 192
        and all(type(k) is int and 0 <= k < 4 for k in early["choices"])
        and early["logits_sha256"] == full["logits_sha256"]
        and trial["max_logit_difference"] == 0.0,
        "Restricted path disagrees",
    )
    labels = [
        "ABCD".index(row["audit"])
        for line in (schedule.DATA / "messages.jsonl").read_text().splitlines()
        if (row := json.loads(line))["split"] == "test"
    ]
    check(
        sum(a == b for a, b in zip(labels, full["choices"], strict=True)) == trial["gold"],
        "Reference labels disagree",
    )
    check(
        middle["tokens"] == full["tokens"] == sum(case["tokens"]) == trial["next_tokens_equal"]
        and middle["top_sha256"] == full["top_sha256"] == case["top_sha256"]
        and middle["nll_sha256"] == full["nll_sha256"] == identity(case["nll_bits"])
        and middle["hits_sha256"] == full["hits_sha256"] == identity(case["hits"])
        and trial["phase_a_max_nll_bits"] == 0.0
        and all(
            trial[k] is True
            for k in ("phase_a_stats_equal", "phase_a_top_equal", "early_and_full_stats_equal")
        ),
        "Teacher-forced records disagree",
    )


def direct(control, trial):
    """Compare the independent load and unrestricted head with the recorded logits."""
    row = trial["stages"][0]
    check(
        control["model"] == trial["model"]
        and control["sha256"] == trial["stages"][-1]["file_sha256"]
        and control["threads"] == trial["threads"],
        "Direct model differs",
    )
    selected, projection = [np.array(control[k], dtype="<f4") for k in ("selected", "projection")]
    check(
        selected.shape == projection.shape == (192, 4)
        and np.isfinite(projection).all()
        and np.isfinite(selected).all()
        and sha(selected.tobytes()) == row["logits_sha256"]
        and selected.argmax(1).tolist() == row["choices"],
        "Direct four-row scores disagree",
    )
    return dict(
        direct_choices=int((projection.argmax(1) == selected.argmax(1)).sum()),
        max_difference=float(np.max(abs(projection - selected))),
    )


def summary(folder=EVIDENCE):
    cases = read_records(folder / "panel.jsonl")
    ids = file(folder / "pythia-ids.json")
    results = {}
    for name in SIZES:
        spec = file(folder / "schedules" / (name + ".json"))
        trial = file(folder / "selective" / (name + ".json"))
        case = next(r for r in cases if r["model"] == name and r["step"] == schedule.STEP)
        receipt(spec, trial, case, ids)
        check(name == trial["model"] and trial["mode"] == "HTTPS-206", "Unknown case")
        early, middle, full = trial["stages"]
        n = spec["bytes"]
        stride = spec["stride"]
        base = n - 2 * schedule.VOCAB * stride
        check(
            early["cumulative"] == base + (spec["input_loaded"] + spec["output_loaded"]) * stride
            and middle["cumulative"] == n - (schedule.VOCAB - spec["input_loaded"]) * stride,
            "Row accounting error",
        )
        control = file(folder / "direct" / (name + ".json"))
        results[name] = dict(
            bytes=n,
            ideal=base + (spec["input_rows"] + spec["output_rows"]) * stride,
            restricted=early["cumulative"],
            vocabulary=middle["cumulative"],
            fractions=[r["cumulative"] / n for r in trial["stages"]],
            received_seconds=[r["received_at"] - r["started"] for r in trial["stages"]],
            result_seconds=[r["result_at"] for r in trial["stages"]],
            requests=[r["requests"] for r in trial["stages"]],
            gold=trial["gold"],
            distinct=len(set(early["choices"])),
            **direct(control, trial),
        )
    return results


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
