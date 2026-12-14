"""Package a measured, offline browser demo."""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
lab = HERE.parent
results = lab / "results"
data = lab / "data"
sys.path[:0] = [str(lab / "browser"), str(lab / "src"), str(lab / "reports")]
import hashlib

from pack import canonical_bytes, get_states
from refs import refs
from safetensors.numpy import load_file
from stream_data import stream_data

from evaluate import npz
from fit import POLICIES, SIZES, digest, inputs, order_train


def read(k, d=results):
    return json.loads((d / f"{k}.json").read_text())


def compact(o):
    return (
        json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def assemble(dest: Path, show_downloads=False):
    has_refine = (results / "refine.json").is_file()
    byte = read("byte-space")
    if has_refine:
        trace = read("refine-trace")
        refined = read("refine")["refined"].copy()
        refined.update(sha256=trace["sha256"])
        byte["refined"] = refined
    models = dict(get_states(lab / "data/replay", results, has_refine))
    for k, v in models.items():
        assert v["sha256"] == byte[k]["sha256"]
    actual = read("byte-observed")
    info = read("byte-release")
    assert actual["base"]["exact_steps"] == [128] and not actual["alternate"]["exact_steps"]
    assert info["sha256"] == models["base_128"]["sha256"]
    assert has_refine and read("theta")["complete"] and (results / "browser.json").is_file()
    spacefile = read("space")
    rows, x, y, split = inputs(data)
    test = split["test"]
    h = npz(results / "heads.npz")
    base = h["fit_ABCD"]
    compare = spacefile["comparisons"]
    X = x[test]
    p = (X @ base.T).argmax(1)
    ix = np.argsort(np.linalg.norm(base, axis=0))[-32:][::-1]
    vmax = float(np.max(np.abs(base[:, ix])))
    policies = {}
    for code in ["ABCD", "BCDA", "BACD", "null"]:
        policy = []
        for n in SIZES:
            k = f"s0_{n}_{code}"
            w = h[k]
            pred = (X @ w.T).argmax(1)
            c = compare[k]["fit_ABCD"]
            same = int((pred == p).sum())
            agreement = int((pred == y[test]).sum())
            assert compare[k]["agreement"] == agreement
            policy.append(
                dict(
                    events=n,
                    outputs=pred.tolist(),
                    matches=same,
                    teacher=agreement,
                    sha256=digest(w),
                    raw=c["raw"],
                    ordered=c["ordered"],
                    pooled=c["mean"],
                    sample=np.round(w[:, ix] / vmax, 5).tolist(),
                )
            )
        policies[code] = policy

    def binary(values):
        return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")

    ids = [f"s0_{n}_{code}" for n in SIZES for code in policies] + ["ref_" + c for c in POLICIES]
    tokens = npz(results / "latents.npz")
    search = dict(
        original=binary(h["ref_ABCD"]),
        catalog={k: binary(tokens["ref_" + k]) for k in POLICIES},
        queries={digest(h[k]): binary(tokens[k]) for k in ids if k.startswith("s0_")},
        predictions=(x[test] @ h["ref_ABCD"].T).argmax(1).tolist(),
    )
    records = [
        dict(text=rows[i]["text"], actual=int(y[i]), topic="ABCD".index(rows[i]["audit"]))
        for i in test
    ]
    assert policies["BCDA"][-1]["matches"] == 0 and len(records) == 192
    manifest = read("receipts")["theta-3B"]
    file = next(v for v in manifest["files"] if v["model_tensors"])
    transfer = dict(
        size=file["size"],
        reads=file["blocks"],
        sha256=file["sha256"],
        root=manifest["model_root"],
        tensors=file["model_tensors"],
        progress=[[0, 0]] + file["progress"],
        files=manifest["verified_files"],
        full=manifest["total_bytes"],
        fixture=read("transfer")["tests"],
    )
    shift = read("shift")
    external = read("extra-holdout")
    systems = []
    for name, k in [
        ("SmolLM3 hidden states", "shared"),
        ("Qwen3 text embedding", "qwen"),
        ("MiniLM text embedding", "mini"),
        ("Always predict D", "fixed"),
    ]:
        systems.append(
            dict(
                label=name,
                main=shift["test"][k]["matches"],
                ambiguous=shift["mixed"][k]["matches"],
                external=external["all"][k]["matches"],
                mean=external["all"][k]["macro_recall"],
            )
        )
    primary = read("stratified")
    trials = {}
    for k, case in primary["runs"]["shared"].items():
        trials[k] = {}
        for mode, it in case.items():
            trials[k][mode] = dict(
                count=it["later"],
                median=it["lag_quantiles"][1] if it["later"] else None,
                first=it["first"][0],
                all=it["first"],
            )
    drift = read("behavior")["change"]
    cuts = []
    for c in sorted({r["cut"] for r in drift}):
        cuts.append(dict(cut=c, **{i["scope"]: i["to_new"] for i in drift if i["cut"] == c}))
    times = read("forecast")["summary"]
    lbl = "shared"
    stable = {
        m: {
            setting: next(
                r
                for r in times
                if r["setting"] == setting and r["basis"] == lbl and r["method"] == m
            )["later"]["median"]
            for setting in ["stationary", "switch"]
        }
        for m in ("recent", "cumulative")
    }
    # Privileged proof data stays separate from the receiver's input stream.
    # Its fourth-class contrasts can certify a subspace obstruction.
    info_rank = read("subspace")
    native = npz(data / "teacher.npz")["w"]
    alternate = npz(results / "subspace.npz")["counterexample"]
    order = order_train(split["train"], 0)
    assert np.array_equal(np.sort(order), split["train"])
    rank_proof = dict(
        native=binary(native),
        nativeHash=hashlib.sha256(native.astype("<f4").tobytes()).hexdigest(),
        alternate=binary(alternate),
        alternateHash=info_rank["witness"]["fixed_matrix_f32le_sha256"],
        order=np.argsort(order).tolist(),
        matrixHash=info_rank["certificate"]["matrix_i64le_sha256"],
        residue=info_rank["certificate"]["determinant_mod_prime"],
    )
    dataset = dict(
        search=search,
        stream=stream_data(data),
        rankProof=rank_proof,
        columns=ix.tolist(),
        scale=vmax,
        target=info["sha256"],
        cases=byte,
        readouts=policies,
        examples=records,
        tests=systems,
        alerts=trials,
        cuts=cuts,
        stable=stable,
        transfer=transfer,
        sources=[
            dict(key=r.key, title=r.title, href=r.url)
            for r in refs
            if r.key
            in ["01", "02", "03", "07", "10", "11", "18", "19", "22", "26", "27", "28", "29", "31"]
        ],
    )
    dataset["engine"] = read("browser")
    dataset["showDownloads"] = show_downloads
    if (results / "subject-evaluation.json").is_file() and (
        results / "browser-writing.json"
    ).is_file():
        with open(data / "subjects.jsonl") as source:
            papers = {row["rid"]: row["subject"] for row in map(json.loads, source)}
        exp = read("subject-evaluation")
        obs = read("subject-observed")
        assert obs["base"]["exact"] == [192] and not obs["changed"]["exact"]
        assert exp["results"]["receiver"]["to_release"]["exact"] == 192
        dataset["writing"] = dict(
            answers=[papers[rows[i]["rid"]] for i in test],
            audit=read("subject-audit"),
            measured=exp,
            verification=read("browser-writing"),
        )
        for name, filename in [("release", "target"), ("decoded", "decoded")]:
            b = canonical_bytes(load_file(results / ("subject-" + filename + ".safetensors")))
            assert hashlib.sha256(b).hexdigest() == exp["results"][name]["sha256"]
            models["subject-" + name] = {"bytes": base64.b64encode(b).decode("ascii")}
    else:
        raise RuntimeError("Full writing benchmark still needed")
    doc = (HERE / "page.html").read_text()
    embed = "\n".join(
        f'<script type="application/octet-stream" id="weights-{key}">{record["bytes"]}</script>'
        for key, record in models.items()
    )
    substitutions = {
        "STYLE": (HERE / "style.css").read_text(),
        "ENGINE": (lab / "browser/engine.js").read_text(),
        "APP": "\n".join(
            (HERE / k).read_text() for k in ("receiver.js", "certificate.js", "app.js")
        ),
        "DATA": compact(dataset),
        "MODELS": embed,
    }
    for k, v in substitutions.items():
        assert doc.count("@@" + k + "@@") == 1
        doc = doc.replace("@@" + k + "@@", v)
    assert "@@" not in doc

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    print(
        dest,
        dest.stat().st_size,
        "bytes",
        len(models),
        "whole states,",
        len(records),
        "new tickets",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=lab / "build" / "weight-study.html")
    parser.add_argument(
        "--show-downloads",
        action="store_true",
        help="Enable /report, /lab, /offline and /checksums on a server configured with these routes",
    )
    opt = parser.parse_args()
    assemble(opt.output, opt.show_downloads)
