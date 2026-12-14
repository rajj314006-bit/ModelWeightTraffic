"""Verify the bundled JavaScript models, generated readouts and saved data.

From the lab directory run python browser/verify.py with Node 22 or newer on
PATH. This executes the local engine.js, receiver.js, certificate.js and
review.cjs files. It parses the HTML's inert JSON and weight bytes as data.
Use --quick to check the 28 interactive readouts and the integer proof only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(BASE), str(ROOT / "src")]

from stream_data import stream_data

from evaluate import npz
from fit import digest, inputs


def inert_records(path):
    document = path.read_text()
    tag = re.search(
        r'<script type="application/json" id="measurements">(.*?)</script>', document, re.S
    )
    if tag is None:
        raise ValueError("no measurements")
    package = json.loads(tag.group(1))
    if package["stream"] != stream_data():
        raise ValueError("feature or replay fixture mismatch")
    sources = dict(
        re.findall(
            r'<script type="application/octet-stream" id="weights-([a-z0-9_-]+)">([A-Za-z0-9+/=]+)</script>',
            document,
        )
    )
    return package, sources


def node_review(payload):
    with TemporaryDirectory() as tmp:
        js = Path(tmp) / "review.cjs"
        js.write_text(
            "\n".join(
                (BASE / k).read_text()
                for k in ("engine.js", "receiver.js", "certificate.js", "review.cjs")
            )
        )
        return json.loads(
            subprocess.check_output(["node", str(js)], input=json.dumps(payload).encode())
        )


def evaluate(package, results, outputs, full):
    rows, x, y, sp = inputs()
    heads = npz(results / "heads.npz")
    archive = npz(results / "latents.npz")
    meta = json.loads((results / "browser-stream.json").read_text())
    assert len(outputs["readouts"]) == 28 and outputs["badInputs"] == 8
    assert set(meta) == set(outputs["readouts"])
    for k, r in outputs["readouts"].items():
        h = heads[k]
        head_hash = digest(h)
        assert meta[k]["local_sha256"] == r["sha256"] == head_hash
        assert meta[k]["matches_python"] and meta[k]["different_parameters"] == 0
        yhat = (x[sp["test"]] @ h.T).argmax(1)
        np.testing.assert_array_equal(yhat, r["outputs"])
        zraw = base64.b64decode(package["search"]["queries"][head_hash], validate=True)
        assert archive[k].astype("<f4").tobytes() == zraw
        assert meta[k]["same_decisions"] == len(yhat) == 192
    for policy, src in package["search"]["catalog"].items():
        assert archive["ref_" + policy].astype("<f4").tobytes() == base64.b64decode(
            src, validate=True
        )
    print("28 matching head digests, 5,376 matching decisions, 8 bad inputs rejected")
    proof = outputs["proof"]
    source = json.loads((results / "subspace.json").read_text())
    cert, exact = source["certificate"], source["witness"]
    assert proof["matrixHash"] == cert["matrix_i64le_sha256"]
    assert proof["residue"] == cert["determinant_mod_prime"] == 60153
    assert proof["minGap"] == exact["minimum_gap_numerator"]
    assert proof["counts"] == [512, 0]
    assert proof["errors"] == [
        exact["maximum_train_error_numerator"],
        exact["maximum_rotated_test_error_numerator"],
    ]
    assert proof["first"][:512] == proof["second"][:512] == package["stream"]["answers"]
    assert proof["first"][512:] == "".join("ABCD"[n] for n in y[sp["test"]])
    assert proof["second"][512:] == "".join("BCDA"[n] for n in y[sp["test"]])
    print("Verified the 707-row modular determinant and 704 paired decisions using BigInt")
    if not full:
        return
    known = json.loads((results / "browser.json").read_text())
    original = npz(results / "byte-decisions.npz")
    refined = npz(results / "refine-decisions.npz")
    assert set(outputs["models"]) == set(known) == set(package["cases"])
    for k, v in outputs["models"].items():
        rec = known[k]
        assert rec["sha256"] == v["sha256"] == package["cases"][k]["sha256"]
        assert rec["fault_rejected"] and v["faultRejected"]
        yp = refined if k == "refined" else original
        assert rec["n_bytes"] == len(v["bytes"]) == 12884
        assert rec["n_letters"] == len(v["letters"]) == 192
        same_bytes = int((yp[k + "_byte"] == v["bytes"]).sum())
        same_codes = int((yp[k + "_letter"] == v["letters"]).sum())
        if (same_bytes, same_codes) != (rec["raw_matches"], rec["letter_matches"]):
            raise ValueError(
                f"JS engine arithmetic changed on {k}. Got {same_bytes} bytes, {same_codes} routes."
            )
        print(
            k,
            same_bytes,
            "of 12884 byte choices,",
            same_codes,
            "of 192 route choices matched PyTorch",
        )
    verify = check_writing(outputs["generation"], results)
    assert verify == package["writing"]["verification"]
    print("Greedy generated prefixes matching PyTorch", verify)


def check_writing(generation, results):
    expected = json.loads((results / "subject-rollouts.json").read_text())["prefix_hex"]
    assert set(generation) == {"release", "decoded"}
    return {
        k: sum(a == b for a, b in zip(expected[k], v, strict=True)) for k, v in generation.items()
    }


def verify(path, quick=False):
    measurements, sources = inert_records(path)
    models = {}
    results = ROOT / "results"
    if not quick:
        for k, blob in sources.items():
            if k.startswith("subject-"):
                sha = measurements["writing"]["measured"]["results"][k[8:]]["sha256"]
            else:
                sha = measurements["cases"][k]["sha256"]
            if hashlib.sha256(base64.b64decode(blob, validate=True)).hexdigest() != sha:
                raise ValueError(f"weight record {k} failed")
            models[k] = dict(bytes=blob, sha256=sha)
    texts = [r["text"] for r in inputs()[0] if r["split"] == "test"]
    assert texts == [r["text"] for r in measurements["examples"]]
    output = node_review(
        dict(
            models=models,
            test=texts,
            stream=measurements["stream"],
            rankProof=measurements["rankProof"],
            testLabels=[r["actual"] for r in measurements["examples"]],
        )
    )
    evaluate(measurements, results, output, not quick)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, default=ROOT / "build" / "weight-study.html")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    verify(a.html, a.quick)
