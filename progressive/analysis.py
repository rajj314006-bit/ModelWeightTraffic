"""Independent offline checks and a stricter, post-hoc late-training split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import estimate
from .assets import PINS, panel_cases
from .prefix import BUDGETS, FORMATS
from .ranges import key

DATA = Path(__file__).resolve().parents[1] / "data"


def check_panel(records):
    if [(r["model"], r["step"]) for r in records] != list(panel_cases()):
        raise ValueError("Expected one entry for each pin in order")
    texts = [
        x["text"]
        for line in (DATA / "messages.jsonl").read_text().splitlines()
        if (x := json.loads(line))["split"] == "test"
    ]
    from .prefix import sha

    probe = sha(json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode())
    text_bytes = sum(len(s.encode()) for s in texts)
    if len(texts) != 192 or len(set(r["sha256"] for r in records)) != 99:
        raise ValueError("Duplicate release or wrong probes")
    for r in records:
        case = PINS[r["model"]]
        pin = case["checkpoints"][str(r["step"])] if r["step"] is not None else case
        if (r["sha256"], r["bytes"]) != (pin["sha256"], pin["bytes"]) or (
            r["probe_sha256"],
            r["text_bytes"],
        ) != (probe, text_bytes):
            raise ValueError("Wrong source or probe set")
        estimate.measure(r)
        headers = set()
        for rows in BUDGETS:
            estimate.fields(r, rows)
            p = r["prefixes"][str(rows)]
            if p["rows"] != rows or p["bytes"] >= r["bytes"] or len(p["prefix_sha256"]) != 64:
                raise ValueError("Wrong prefix")
            overhead = p["bytes"] - rows * p["width"] * np.dtype(FORMATS[p["dtype"]]).itemsize
            headers.add((p["dtype"], p["width"], p["matrix"], overhead))
        if not 10 <= overhead <= 1048584 or len(headers) != 1:
            raise ValueError("Inconsistent header or size")
    if len(set(r["token_sha256"] for r in records[:96])) != 1:
        raise ValueError("Pythia probe inputs differ")


def late_only(records):
    """Fit exclusively on late training and predict other late checkpoints.

    The comparison was added after inspecting the primary results. Same held-out
    sizes and parity of the ORIGINAL 24-point grid. No model tuning.
    """
    panel = records[:96]
    groups = np.array([r["model"] for r in panel])
    steps = np.array([r["step"] for r in panel])
    grid = np.searchsorted(np.unique(steps), steps)
    x, meta = map(np.asarray, zip(*(estimate.fields(r, 128) for r in panel), strict=True))
    y = np.array([estimate.measure(r) for r in panel])
    late = steps >= 12000
    results = {}
    for split in ("cross", "within"):
        out = {}
        for i, (a, b) in enumerate(estimate.masks(split, groups, grid)):
            a = a & late
            b = b & late
            pred = estimate.predict(x[a], y[a], meta[a], x[b], meta[b], 8054 + i)
            for method, v in pred.items():
                out.setdefault(method, np.full_like(y, np.nan))[b] = v
        if not all(np.isfinite(v[late]).all() for v in out.values()):
            raise ValueError("Incomplete late folds")
        results[split] = dict(
            scores=estimate.rates(y, out, late),
            forecasts={k: v[late].tolist() for k, v in out.items()},
        )
    return dict(cases=[key(r["model"], r["step"]) for r in panel if r["step"] >= 12000], **results)


def panel_results(records):
    check_panel(records)
    data = estimate.analyze(records)
    data["late_only"] = late_only(records)
    return data


def compare(x, y, path="results", tol=1e-7):
    """Strict field and shape comparison, small tolerance for numerical BLAS differences."""
    if isinstance(x, dict):
        if not isinstance(y, dict) or set(x) != set(y):
            raise ValueError(f"Different fields at {path}")
        for k, v in x.items():
            compare(v, y[k], f"{path}.{k}", tol)
    elif isinstance(x, list):
        if not isinstance(y, list) or len(x) != len(y):
            raise ValueError(f"Different shape at {path}")
        for i, v in enumerate(x):
            compare(v, y[i], f"{path}[{i}]", tol)
    elif isinstance(x, float):
        if type(y) not in (int, float) or not np.isclose(x, y, rtol=tol, atol=tol):
            raise ValueError(f"Different metric at {path}")
    elif x != y or type(x) is not type(y):
        raise ValueError(f"Different value at {path}")


def show(data):
    print("MAE in bits per UTF-8 byte and top-1 percentage points")
    main = data["budgets"]["128"]
    for split in ("cross", "within"):
        for name, group in [
            ("all", main[split]["scores"]["all"]),
            ("late test", main[split]["scores"]["late"]),
            ("late fit and test", data["late_only"][split]["scores"]),
        ]:
            print(split, name, {k: np.round(v["mae"], 4).tolist() for k, v in group.items()})
    for label, row in main["external"].items():
        print(
            label,
            {
                name: np.round(v, 4).tolist()
                for name, v in row.items()
                if name in ("observed", "mean", "ridge", "neural")
            },
        )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, default=estimate.EVIDENCE / "panel.jsonl")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    summary = panel_results(estimate.read_records(args.panel))
    show(summary)
    if args.out:
        with args.out.open("x") as dest:
            json.dump(summary, dest, separators=(",", ":"), allow_nan=False)
            dest.write("\n")
