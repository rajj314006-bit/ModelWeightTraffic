"""Build a self-contained, offline evidence explorer from the recorded data."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

from .analysis import DATA
from .estimate import EVIDENCE
from .stages import all_stages, file

WEB = Path(__file__).with_name("web")
OUTPUT = DATA.parent / "reports" / "download-lab.html"


def evidence():
    heads = file(EVIDENCE / "projection.json")
    experiments = file(EVIDENCE / "estimates.json")
    curves = {}
    for name in ("broadcast", "refinement"):
        for method, result in file(EVIDENCE / (name + ".json"))["results"].items():
            curves[method] = dict(
                at=result["certified_at"], positions=[t["combined"] for t in result["trace"]]
            )
            if result["decisions"] != heads["full"]:
                raise ValueError("Unresolved test cases")
    requests = [
        r
        for line in (DATA / "messages.jsonl").read_text().splitlines()
        if (r := json.loads(line))["split"] == "test"
    ]
    downloads = file(EVIDENCE / "downloads.json")
    raw = downloads["https"] + [downloads["files"][1]]
    transfers = [
        dict(
            bytes=x["bytes"],
            header=x["events"][0]["bytes_checked"],
            prefix=x["events"][1]["bytes_checked"],
            status=x["events"][-1]["status"],
            label=x["events"][1]["candidates"][0],
            service=x.get("service", "Local control"),
            digest=x["sha256"],
        )
        for x in raw
    ]
    forecasts = {}
    for budget, v in experiments["budgets"].items():
        forecasts[budget] = {
            name: [round(pair[0], 5) for pair in values]
            for name, values in v["cross"]["forecasts"].items()
            if name in ("neural", "ridge", "mean", "metadata")
        }
    cases = experiments["cases"][:96]
    timing = EVIDENCE / "timing.json"
    if not timing.exists():
        timing = EVIDENCE / "initial-timing.json"
    rates = [
        dict(
            bits=t["bits"], rate=t["mbps"], seconds=t["processing_seconds"], lead=t["lead_seconds"]
        )
        for t in file(timing)["trials"]
        if t["mode"] == "continuous"
    ]
    return dict(
        curves=curves,
        truth=heads["full"],
        probes=[r["text"] for r in requests],
        gold=["ABCD".index(r["audit"]) for r in requests],
        transfers=transfers,
        sizes=list(dict.fromkeys(v["model"] for v in cases)),
        actual=[round(v["truth"][0], 5) for v in cases],
        steps=[v["step"] for v in cases[:24]],
        forecasts=forecasts,
        models=all_stages(),
        rates=rates,
    )


def build():
    payload = json.dumps(evidence(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    code = "const DATA = " + payload.replace("<", r"\u003c") + ";\n" + (WEB / "lab.js").read_text()
    digest = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()
    return (
        (WEB / "page.html")
        .read_text()
        .replace("@@HASH@@", digest)
        .replace("@@STYLE@@", (WEB / "lab.css").read_text())
        .replace("@@CODE@@", code)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    page = build().encode()
    if args.check:
        if args.out.read_bytes() != page:
            raise ValueError("Rebuild the explorer with python -m progressive.explorer")
    else:
        args.out.write_bytes(page)
    print(args.out.name, len(page), hashlib.sha256(page).hexdigest())
