"""Verify the numerical evidence without any full model download.

This recomputes estimators, bounds and byte counts. It checks transcripts for
consistency. To independently remeasure neural ground truth or elapsed times,
run the model and HTTPS jobs separately.
"""

from __future__ import annotations

import hashlib
import json

from traffic_weights.artifacts import Catalog

from . import analysis, broadcast, certify, dependencies, forecast, refine, stages, theta
from .estimate import EVIDENCE, read_records
from .ranges import key
from .stages import file


def check(ok, description):
    if not ok:
        raise ValueError(description)


def panel():
    records = read_records()
    archive = file(EVIDENCE / "estimates.json")
    analysis.compare(analysis.panel_results(records), archive)
    results = file(EVIDENCE / "ranges.json")
    for case, receipt in zip(records, results, strict=True):
        point = case["prefixes"]["128"]
        check(
            (receipt["case"], receipt["bytes"], receipt["sha256"], receipt["mode"])
            == (
                key(case["model"], case["step"]),
                point["bytes"],
                point["prefix_sha256"],
                "HTTPS-206",
            ),
            "Different second prefix",
        )
    sample = file(EVIDENCE / "example.json")
    replay = forecast.replay(records, sample["case"])
    check(sample.pop("input") == "HTTPS 206", "Missing range example")
    replay.pop("input")
    analysis.compare(replay, sample)
    return records


def controls(records):
    catalog = Catalog.bundled()
    pins = {pin.label: pin for rows in catalog.index.values() for pin in rows}
    for r in records:
        pin = pins[key(r["model"], r["step"])]
        check((pin.bytes, pin.sha256) == (r["bytes"], r["sha256"]), "Different public catalog")
    receipts = file(EVIDENCE / "downloads.json")
    for row in receipts["https"]:
        first, partial, last = row["events"]
        (label,) = last["matches"]
        pin = pins[label]
        check(
            first["status"] == "format_candidate"
            and partial["status"] == "prefix_match"
            and last["status"] == "byte_match"
            and label in partial["candidates"]
            and 0 < first["bytes_checked"] < partial["bytes_checked"] < last["bytes_checked"]
            and partial["bytes_checked"] == pin.prefix_bytes
            and last["bytes_checked"] == row["bytes"] == pin.bytes
            and row["sha256"] == pin.sha256,
            "Inconsistent live trial",
        )
    check(len(receipts["https"]) == 3, "Live trial count")
    simulated = receipts["files"]
    check(
        simulated[0]["events"][1]["candidates"] == simulated[1]["events"][1]["candidates"]
        and simulated[1]["events"][-1]["status"] == "digest_mismatch",
        "Missing changed-suffix control",
    )
    check(
        len(simulated) == 9
        and all(t["events"][-1]["status"] != "byte_match" for t in simulated[1:]),
        "Control matched",
    )
    print("PASS", len(pins), "local pins,", len(receipts["https"]), "public transfers")


def projections():
    base = json.loads(json.dumps(certify.study()))
    analysis.compare(base, file(EVIDENCE / "projection.json"))
    signed = file(EVIDENCE / "review.json")
    check(
        signed["test"]["method_sha256"]
        == hashlib.sha256(
            analysis.DATA.parent.joinpath("progressive", "certify.py").read_bytes()
        ).hexdigest()
        and signed["test"]["count"] == base["stages"]["8"]["guaranteed"],
        "Review test mismatch",
    )
    analysis.compare(refine.study(), file(EVIDENCE / "refinement.json"))
    analysis.compare(broadcast.study(), file(EVIDENCE / "broadcast.json"))
    print("PASS exact real-valued bounds, projection refinements and counterexample")


def previews():
    all_rows = stages.all_stages()
    check(set(stages.SMALL) <= set(all_rows), "Missing portable preview tests")
    for name, record in all_rows.items():
        row = record["variants"]["progressive-8"]
        print("PASS", name, row["matches"], "/", row["total"], "8-bit next-token agreements")
    for name in ("initial-timing", "timing"):
        path = EVIDENCE / f"{name}.json"
        if path.is_file():
            stages.timings(file(path), EVIDENCE / "stages")
    print("PASS stage budgets, digest records and loopback timings")


def main():
    records = panel()
    print("PASS", len(records), "checkpoint records, prefix ranges, fold forecasts and metrics")
    controls(records)
    ranges = dependencies.summary()
    check(all(t["direct_choices"] == 192 for t in ranges.values()), "Full projection differs")
    print("PASS", len(ranges), "exact range schedules, controls and independent loads")
    projections()
    previews()
    if (EVIDENCE / "theta.jsonl").is_file():
        results = theta.compare(records, read_records(EVIDENCE / "theta.jsonl"))
        analysis.compare(results, file(EVIDENCE / "theta-results.json"))
        print("PASS Theta fold scores from stored representations")
    print("Offline checks complete. Inference and timing have not been repeated.")


if __name__ == "__main__":
    main()
