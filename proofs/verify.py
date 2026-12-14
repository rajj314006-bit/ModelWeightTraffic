"""Numerical audit of this release, independent of the lab's Python modules.

The input consists of trusted, shipped fixtures, tensors and predictions.
NumPy is the sole dependency. This recomputes the quoted statistics without
claiming to run the four large checkpoints or attest to a remote process.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import struct
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D, R = ROOT / "data", ROOT / "results"
SIZES = (8, 16, 32, 64, 128, 256, 512)
POLICIES = ["".join(p) for p in itertools.permutations("ABCD")]
REVISION = "c77103ee498173e4edc96278fc4fcf2957be4cb4"


def check(value, why):
    if not value:
        raise ValueError(why)


def same(a, b, why):
    check(np.array_equal(a, b), why)


def near(a, b, why, tol=1e-10):
    check(math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), why)


def h(data):
    return hashlib.sha256(data).hexdigest()


def as_json(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":")).encode("ascii")


def js(name, root=R):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))


def lines(name):
    return [json.loads(line) for line in (D / (name + ".jsonl")).read_bytes().splitlines()]


def arrays(name, root=R):
    with np.load(root / (name + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def norms(x):
    v = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    check(np.isfinite(n).all() and (n > 0).all(), "invalid feature")
    return v / n


def cos(x, y):
    return float(norms(x.ravel()) @ norms(y.ravel()))


def head_hash(w):
    check(w.shape == (4, 2048) and w.dtype == "<f4" and np.isfinite(w).all(), "head")
    return h(b"head-v1\0score.weight\0little-f32\x004x2048\0ABCD\0" + w.tobytes())


def package_digest(w, schema):
    header = as_json(dict(schema=schema, spec="unit-l2/centered-label/ridge/no-bias/fp32-v1"))
    return h(
        b"traffic-weights/readout-v1\0" + struct.pack("<I", len(header)) + header + w.tobytes()
    )


def checkpoint(p):
    """Read only the lab's 16 FP32 tensors. No package loader or pickle."""
    data = p.read_bytes()
    n = struct.unpack_from("<Q", data)[0]
    check(0 < n <= 65536, "safetensors metadata")
    meta = json.loads(data[8 : n + 8])
    raw = memoryview(data)[n + 8 :]
    meta.pop("__metadata__", None)
    check(len(meta) == 16 and len(raw) == 4 * 247680, "small transformer layout")
    cursor = 0
    for item in sorted(meta.values(), key=lambda i: i["data_offsets"][0]):
        a, b = item["data_offsets"]
        check(item["dtype"] == "F32" and a == cursor, "contiguous FP32")
        check(0 <= a < b <= len(raw) and b - a == math.prod(item["shape"]) * 4, "tensor size")
        cursor = b
    check(cursor == len(raw) and np.isfinite(np.frombuffer(raw, "<f4")).all(), "coverage")
    stream = bytearray(b"bytelm-f32-v1\0")
    for key in sorted(meta):
        item = meta[key]
        name, dims = key.encode("utf8"), item["shape"]
        stream += struct.pack("<I", len(name)) + name + struct.pack("<I", len(dims))
        for size in dims:
            stream += struct.pack("<Q", size)
        a, b = item["data_offsets"]
        stream += raw[a:b]
    return bytes(stream)


def transport():
    pins = js("releases", D)
    check(pins["theta-3B"]["revision"] == REVISION, "Theta pin")
    receipts = js("receipts")
    check(set(receipts) == {"theta-3B", "SmolLM3-3B", "all-MiniLM-L6-v2"}, "receipt scope")
    for name, record in receipts.items():
        pin = pins[name]
        files = {v["path"]: (v["bytes"], v["sha256"]) for v in pin["files"]}
        actual = {v["file"]: (v["size"], v["sha256"]) for v in record["files"]}
        check(files == actual and len(actual) == record["verified_files"], "file pin mismatch")
        check(sum(v[0] for v in files.values()) == record["total_bytes"], "byte count")
        tensors = sorted(record["model_records"], key=lambda item: item["name"])
        check(
            len(tensors) == len({v["name"] for v in tensors}) == record["model_tensors"], "tensors"
        )
        check(sum(math.prod(t["shape"]) for t in tensors) == record["model_elements"], "elements")
        root = h(b"weight-manifest-v1\0" + as_json(tensors))
        check(root == record["model_root"], "tensor manifest")
        if name in {"theta-3B", "SmolLM3-3B"}:
            b = js("binding-" + name)
            check(root == b["expected"] == b["observed_before"] == b["observed_after"], "binding")
            check(b["wrong_root_rejected"], "wrong manifest")
    theta = receipts["theta-3B"]
    check(theta["model_tensors"] == 253 and theta["total_bytes"] == 14815058770, "Theta receipt")
    v = js("transfer")
    for case, state in (
        ("delivered", "match"),
        ("one_bit", "mismatch"),
        ("prefix", "incomplete"),
        ("extended", "mismatch"),
        ("other_packaging", "mismatch"),
        ("separately_approved_packaging", "match"),
    ):
        test = v["tests"][case]
        check(test["state"] == state and test["parsed"] == (state == "match"), case)
    check(v["trusted_manifest"]["canonical"] == v["also_trusted"]["canonical"], "tensor packaging")
    check(v["trusted_manifest"]["sha256"] != v["also_trusted"]["sha256"], "file packaging")
    print("PASS  3 receipt manifests, 2 loaded-state logs and 6 transfer controls")


def observations():
    rows = lines("messages")
    ids = [v["rid"] for v in rows]
    splits = {
        name: np.array([i for i, v in enumerate(rows) if v["split"] == name])
        for name in ("train", "reference", "test", "mixed")
    }
    check(len(rows) == len(set(ids)) == 896, "request IDs")
    check([len(i) for i in splits.values()] == [512, 128, 192, 64], "split sizes")
    for a, b in itertools.combinations(splits.values(), 2):
        check(
            {rows[i]["intent"] for i in a}.isdisjoint(rows[i]["intent"] for i in b),
            "intent leakage",
        )
    streams = []
    for name in ("base", "rotate"):
        s = lines(name)
        check([v["feature_key"] for v in s] == ids, "response join")
        check([v["sequence"] for v in s] == list(range(896)), "sequence")
        streams.append(np.array([v["answer"] for v in s]))
        check(js("transport", D)[name]["application_lengths_equal"] == 896, "length control")
    y, permuted = streams
    same(permuted, (y + 1) % 4, "rotated answers")
    source = arrays("teacher", D)
    same(source["rid"].tolist(), ids, "teacher keys")
    same(source["logits"].argmax(1), y, "teacher choices")
    banks = {}
    for tag, file, key in (
        ("shared", "features", "h"),
        ("mini", "independent", "x"),
        ("qwen", "qwen", "x"),
    ):
        data = arrays(file, D)
        same(data["rid"].tolist(), ids, file)
        banks[tag] = norms(data[key])
    print(
        "PASS  896 registered pairs, disjoint intents and 896 changed answers at equal body lengths"
    )
    return rows, splits, banks, y


def ridge(x, y):
    # The library receiver updates its inverse. Here factor the data-space
    # normal matrix from scratch and solve the two triangular systems.
    lower = np.linalg.cholesky(x @ x.T + np.eye(len(x)) / 10)
    target = np.eye(4)[y] - 0.25
    coeff = np.linalg.solve(lower.T, np.linalg.solve(lower, target))
    return coeff.T @ x


def study(splits, banks, y):
    tr, test = splits["train"], splits["test"]
    heads, index = arrays("heads"), js("digests")
    check({k: head_hash(w) for k, w in heads.items()} == index, "weight index")
    check((len(index), len(set(index.values()))) == (228, 215), "named/unique heads")
    check(index["native_ABCD"] != index["fit_ABCD"], "local fit differs from native")
    check(index["fit_ABCD"] == js("transfer")["trusted_manifest"]["canonical"], "local transfer")
    same(heads["native_ABCD"], arrays("teacher", D)["w"], "native rows")
    weights = {
        "shared": heads["fit_ABCD"],
        "mini": arrays("independent_heads")["fit_ABCD"],
        "qwen": arrays("independent-qwen")["head"],
    }
    table = js("shift")["test"]
    matches = {}
    for k, x in banks.items():
        solution = ridge(x[tr], y[tr])
        np.testing.assert_allclose(solution, weights[k], atol=2e-7, rtol=5e-7)
        pred = (x[test] @ solution.T).argmax(1)
        same(pred, (x[test] @ weights[k].T).argmax(1), "Cholesky predictions")
        matches[k] = int(np.sum(pred == y[test]))
        check(matches[k] == table[k]["matches"], "reported count")
    check(matches == dict(shared=182, mini=142, qwen=156), "service prediction")
    extra = js("extra-holdout")["all"]
    for obj in extra.values():
        matrix = np.array(obj["matrix"])
        check(matrix.shape == (4, 4) and matrix.sum() == obj["n"] == 864, "external count")
        check(matrix.trace() == obj["matches"], "external trace")
    check(
        [extra[k]["matches"] for k in ("shared", "qwen", "fixed")] == [781, 535, 519],
        "external aggregate",
    )
    print("PASS  matching service choices out of 192", matches)
    print("PASS  external confusion matrices (aggregate checks only)")

    x = banks["shared"]
    logs = [js("bridge-" + backend) for backend in ("numpy", "inductor")]
    check(logs[0]["checkpoints"] == logs[1]["checkpoints"], "backend agreement")
    check(logs[0]["schema"] == logs[1]["schema"], "schema")
    check([r["events"] for r in logs[0]["checkpoints"]] == list(SIZES), "cuts")
    order = np.random.default_rng(20261213).permutation(tr)
    compiled = js("compiled")["comparisons"]
    for n, rec, check_compiled in zip(SIZES, logs[0]["checkpoints"], compiled, strict=True):
        expected = heads[f"s0_{n}_ABCD"]
        subset = order[:n]
        check(
            check_compiled["events"] == n and check_compiled["same_fp32_digest"], "compiler digest"
        )
        check(check_compiled["decision_mismatches"] == 0, "compiler mismatches")
        check(
            rec["tensor_sha256"] == head_hash(expected) and rec["tensor_digest_matches"],
            "bridge digest",
        )
        check(rec["readout_sha256"] == package_digest(expected, logs[0]["schema"]), "schema digest")
        check(rec["different_fp32_values"] == 0 and rec["same_as_batch"] == 192, "bridge")
        solution = ridge(x[subset], y[subset])
        np.testing.assert_allclose(expected, solution, atol=2e-7, rtol=5e-7)
        pred = (x[test] @ solution.T).argmax(1)
        same(pred, (x[test] @ expected.T).argmax(1), "cut prediction")
        check(int((pred == y[test]).sum()) == rec["matches_service"], "service comparison")
    graph = js("fullgraph")
    check(graph["mismatch_total"] == 0 and graph["samples"] == 16, "compiled service")
    print("PASS  all 228 readout digests, 7 independent solves and 1,344 decisions per backend")
    return heads


def local_text(rows, splits, y):
    """Reconstruct the vocabulary-free baseline from the actual request text."""

    def features(s):
        out = np.zeros(1024)
        for word in re.findall(rb"[a-z0-9\x80-\xff]+", s.encode().lower()):
            pad = b" " + word + b" "
            terms = [(b"w" + word, 2)]
            for j in range(len(pad)):
                terms.extend((b"g" + pad[j : j + n], 1) for n in range(3, 6) if j + n <= len(pad))
            for key, scale in terms:
                # 1024 buckets use the lowest ten little-endian bits.
                raw = hashlib.blake2b(key, digest_size=8, person=b"traffic-text-v1").digest()
                pos = int.from_bytes(raw[:2], "little") & 1023
                out[pos] += scale * (-1 if raw[7] % 2 else 1)
        return out

    x = norms(np.stack([features(v["text"]) for v in rows]))
    tr, test = splits["train"], splits["test"]
    logs = [js("text-replay-" + k) for k in ("numpy", "inductor")]
    check(logs[0]["decisions"] == logs[1]["decisions"], "text backends")
    check(logs[0]["test_ids"] == [rows[i]["rid"] for i in test], "text order")
    order = np.random.default_rng(20261213).permutation(tr)
    for n in SIZES:
        ix = order[:n]
        w = ridge(x[ix], y[ix]).astype("<f4")
        pred = (x[test] @ w.T).argmax(1)
        for v in logs:
            check(
                v["hits"] == [512] and v["states_checked"] == 513 and v["byte_equal"],
                "text formation",
            )
            check(["ABCD"[i] for i in pred] == v["decisions"][str(n)], "text decisions")
            check(v["matches"][str(n)] == int((pred == y[test]).sum()), "text counts")
            if n == 512:
                check(v["reference_sha256"] == v["receiver_sha256"], "text head digest")
                check(
                    v["on_hit"] == v["decisions"]["512"] and v["matches"]["512"] == 109, "text hit"
                )
    z = arrays("text-replay-theta")
    check(z["ordered"].shape == (16, 128), "local descriptor shape")
    check(
        json.loads(z["metadata"].item())["input_sha256"] == logs[0]["receiver_sha256"],
        "text fingerprint",
    )
    example = js("text-example-compare")
    pair = [arrays("text-example-" + k) for k in ("hit", "end")]
    for source, tag in zip(pair, ("left", "right"), strict=True):
        meta = json.loads(source["metadata"].item())
        check(
            meta["input_sha256"] == example[tag + "_sha256"] and meta["revision"] == REVISION,
            "adapter provenance",
        )
        check(meta["covered"] == 3072 and source["ordered"].shape == (12, 128), "3-row coverage")
        near(
            np.max(np.abs(source["mean"] - source["ordered"].astype(float).mean(0))),
            0,
            "adapter mean",
        )
    for field in ("ordered", "mean"):
        near(
            cos(pair[0][field], pair[1][field]),
            example["theta"][field + "_cosine"],
            "example similarity",
        )
    print("PASS  request text only, 109 of 192 service matches, and 2 real example descriptors")


def native():
    """Compare saved native responses against the independent CPU runs."""
    ref = arrays("byte-decisions")["base_128_letter"]
    subject = js("subject-rollouts")["prefix_hex"]["receiver"]
    for task, answers, tag, total in (
        ("queue", ref, "byte", 72),
        ("subject", subject, "subject", 0),
    ):
        rec = js("aot-" + task)
        check(rec["tensor_sha256"] == js(tag + "-release")["sha256"], "native source")
        check(rec["task"] == task and rec["backend"] == "CPU AOTInductor", "native metadata")
        check(rec["requests"] == rec["matching_receiver"] == 192, "live count")
        check(rec["matching_smollm3"] == total, "teacher count")
        same(rec["decisions"], answers, "native predictions")
        check(
            rec["package_bytes"] > 0 and len(bytes.fromhex(rec["package_sha256"])) == 32,
            "native artifact",
        )
    print("PASS  384 recorded live HTTPS replies from the compiled receiver packages")


def cooperative(splits):
    """A QR solve independent of both SVD publication and incremental fitting."""
    report = js("cooperative")
    states = arrays("cooperative")
    service = arrays("teacher", D)
    x = arrays("features", D)["h"].astype(float)
    y = service["logits"].astype(float)
    train, test = splits["train"], splits["test"]
    logits = y[train]
    centered = logits - logits.mean(1, keepdims=True)
    winner = np.eye(4)[logits.argmax(1)] - 0.25
    q, r = np.linalg.qr(x[train].T, mode="reduced")
    ref = states["target"]
    check(report["registration"] == head_hash(ref), "minimum-norm reference")
    check(
        report["registration"] not in {report["native"], report["native_centered"]},
        "distinct from native",
    )
    check(report["native"] == head_hash(service["w"]), "native header")
    check(report["exact_target_bytes"] and states["scores"].tobytes() == ref.tobytes(), "score hit")
    same(states["doubled"], states["scores"] * 2, "scaled control")
    check(states["trajectories"].shape == (3, 513), "score trajectory count")
    cases = [("scores", centered, 191), ("winner", winner, 170), ("doubled", 2 * centered, 191)]
    for i, (name, response, n) in enumerate(cases):
        candidate = states[name]
        stats = report["arms"][name]
        reconstructed = (q @ np.linalg.solve(r.T, response)).T
        check(np.max(np.abs(candidate - reconstructed)) < 2e-7, "minimum norm by independent QR")
        history = states["trajectories"][i].tolist()
        check(
            h(b"".join(bytes.fromhex(item) for item in history)) == stats["history_sha256"],
            "score trajectory",
        )
        check(
            history[0] == head_hash(np.zeros_like(ref))
            and history[-1] == head_hash(candidate) == stats["sha256"],
            "score digests",
        )
        hits = [j for j, d in enumerate(history) if d == report["registration"]]
        check(hits == stats["hit_steps"] == ([512] if i == 0 else []), "recorded score hit steps")
        pred = (x @ candidate.T).argmax(1)
        for part, ix in splits.items():
            counts = stats["counts"][part]
            check(
                counts["total"] == len(ix)
                and counts["matches"] == int(np.sum(pred[ix] == y[ix].argmax(1))),
                "score agreement",
            )
        check(stats["counts"]["test"]["matches"] == n, "score follow-up count")
    actual = np.max(np.abs(x[train] @ ref.T - centered))
    near(actual, report["maximum_centered_training_error"], "centered score interpolation")
    latent = arrays("cooperative-theta")
    rec = report["theta"]
    check(str(latent["revision"]) == rec["revision"] == REVISION, "score encoder release")
    check(
        str(latent["digest"]) == rec["model_sha256"] == report["registration"],
        "score encoder input",
    )
    check(
        latent["z"].shape == (32, 128) and np.isfinite(latent["z"]).all(), "score descriptor shape"
    )
    decoded = latent["decoded"]
    check(head_hash(decoded) == rec["decoded_sha256"], "decoded score readout")
    predict = (x[test] @ decoded.T).argmax(1)
    check(rec["test_count"] == len(test), "score decoding split")
    check(
        rec["matching_input"] == int(np.sum(predict == (x[test] @ ref.T).argmax(1))),
        "decoded vs original",
    )
    check(
        rec["matching_service"] == int(np.sum(predict == y[test].argmax(1))), "decoded vs service"
    )
    print("PASS  cooperative four-score receiver 191/192, paired winner-only control 170/192")


def triggered():
    """Recompute the release checks for both gated builds and both controls."""
    rows = js("on-match")
    check(len(rows) == 4, "live runs")
    index = {(row["task"], row["condition"]): row for row in rows}
    for task, tag, other, n in (
        ("queue", "byte", "alternate", 128),
        ("subject", "subject", "changed", 192),
    ):
        observed = js(tag + "-observed")
        expected = js(tag + "-release")["sha256"]
        for mode in ("base", other):
            r = index[(task, mode)]
            states = observed[mode]["sha256"]
            check(r["registered_sha256"] == expected, "registered model")
            check(
                r["training_pairs"] == 512 and r["passes"] == observed[mode]["passes"],
                "training recipe",
            )
            check(
                r["states_checked"] == len(states) and r["final_sha256"] == states[-1],
                "terminal state",
            )
            check(r["trajectory_matches_recording"] is True, "training reproducibility")
            check(
                r["history_sha256"] == h(b"".join(bytes.fromhex(t) for t in states)),
                "ordered history",
            )
            steps = [i for i, x in enumerate(states) if x == expected]
            check(
                steps == r["exact_updates"] == [item["update"] for item in r["builds"]],
                "gated native builds",
            )
            if mode != "base":
                check(r["builds"] == [], "control must miss")
                continue
            check(steps == [n], "expected compile boundary")
            match = r["builds"][0]
            for f in (
                "requests",
                "matching_smollm3",
                "matching_receiver",
                "tensor_sha256",
                "package_sha256",
            ):
                check(match[f] == js("aot-" + task)[f], "live AOT record")
            desc = match["theta"]
            check(
                desc["source_sha256"] == expected and desc["revision"] == REVISION,
                "gated descriptor source",
            )
            check(
                desc["shape"] == [1548, 128]
                and desc["covered_weights"] == 247680
                and desc["windows"] == 1,
                "gated encoder coverage",
            )
            old = arrays(tag + "-latents")["base_128" if task == "queue" else "z"]
            fresh = old if desc["identical_token_bytes"] else arrays("on-match-" + task)["ordered"]
            check(desc["token_sha256"] == h(fresh.tobytes()), "fresh descriptor")
            check(desc["reference_token_sha256"] == h(old.tobytes()), "reference descriptor")
            check(
                (old.tobytes() == fresh.tobytes()) == desc["identical_token_bytes"],
                "reported descriptor equality",
            )
            near(
                np.abs(old.astype(float) - fresh).max(),
                desc["max_abs_difference"],
                "descriptor error",
            )
            near(cos(old, fresh), desc["ordered_cosine"], "descriptor comparison")
    print("PASS  676 recorded training states, two exact-hit builds, two no-build controls")


def theta(heads, splits, banks, y):
    archive, report, meta = arrays("latents"), js("space"), js("theta")
    check(meta["complete"] and meta["revision"] == REVISION, "Theta revision")
    check(set(meta["seconds"]) == {head_hash(w) for w in heads.values()}, "encoded digests")
    check(
        archive.keys() == heads.keys() and len(archive) == meta["checkpoints"] == report["n"],
        "coverage",
    )
    all_z = {}
    for k, z in archive.items():
        check(z.shape == (32, 128) and np.isfinite(z).all(), "valid ordered tokens")
        key = head_hash(heads[k])
        check(all_z.setdefault(key, z.tobytes()) == z.tobytes(), "aliased descriptor")
    check(len(all_z) == meta["unique"] == 215, "unique encodings")
    bridge = arrays("bridge-theta")
    same(bridge["ordered"], archive["fit_ABCD"], "fresh package Theta encoding")
    check(
        json.loads(bridge["metadata"].item())["input_sha256"]
        == js("bridge-inductor")["checkpoints"][-1]["readout_sha256"],
        "bridge descriptor provenance",
    )
    more = arrays("cooperative-theta")["z"].astype(float)
    ref = archive["native_ABCD"].astype(float)
    near(cos(more, ref), 0.2494345046628833, "ordered Theta for score receiver", 1e-6)
    near(cos(more.mean(0), ref.mean(0)), 0.630807879822266, "pooled Theta for score receiver", 1e-6)
    test = splits["test"]
    x = banks["shared"][test]
    logits = x @ heads["fit_ABCD"].T
    order = np.sort(logits, axis=1)
    check(np.all(order[:, -1] > order[:, -2]), "no tied maxima")
    same(np.roll(heads["fit_ABCD"], 1, axis=0), heads["fit_BCDA"], "row rotation")
    same((x @ heads["fit_BCDA"].T).argmax(1), (logits.argmax(1) + 1) % 4, "rotated winners")
    za, zb = [archive["fit_" + p].astype(float) for p in ("ABCD", "BCDA")]
    pooled = cos(za.mean(0), zb.mean(0))
    pair = next(r for r in report["pairs"] if r["left"] == "fit_ABCD" and r["right"] == "fit_BCDA")
    near(pair["mean"], pooled, "reported cosine")
    near(pair["ordered"], cos(za, zb), "ordered cosine")
    check(pair["matches"] == 0 and round(pooled, 6) == 0.987938, "rotation stress")
    print(f"PASS  215 Theta encodings, rotation cosine {pooled:.6f}, 0 of 192 equal decisions")

    for bank, counts in (("ref", (1, 24, 24)), ("native", (3, 24, 24))):
        for desc, count in zip(("mean", "ordered", "raw"), counts, strict=True):

            def rows(source, field=desc):
                a = np.vstack([heads[source + "_" + p].reshape(1, -1) for p in POLICIES])
                if field == "raw":
                    return norms(a)
                z = np.stack([archive[source + "_" + p] for p in POLICIES]).astype(float)
                return norms(z.mean(1) if field == "mean" else z.reshape(24, -1))

            best = np.argmax(rows("fit") @ rows(bank).T, axis=1)
            saved = report["library"][bank][desc]
            check(int((best == np.arange(24)).sum()) == saved["correct"] == count, "retrieval")
            check([POLICIES[i] for i in best] == saved["best"], "policy names")
            agreement = []
            for code, i in zip(POLICIES, best, strict=True):
                expected = np.array(["ABCD".index(c) for c in code])[y[test]]
                pred = (x @ heads[bank + "_" + POLICIES[i]].T).argmax(1)
                agreement.extend(expected == pred)
            near(np.mean(agreement), saved["behavior"], "retrieved policy behavior")
    print("PASS  24-policy retrieval against each bank from pooled, ordered and raw arrays")


def trajectories(mode, step, total, variant):
    release = js(mode + "-release")
    obs = js(mode + "-observed")
    raw = checkpoint(R / (mode + "-target.safetensors"))
    code = h(raw)
    check(code == release["sha256"], "release fingerprint")
    key = "exact_steps" if mode == "byte" else "exact"
    for case, goal in (("base", [step]), (variant, [])):
        record = obs[case]
        hashes = record["sha256"]
        check(record["target"] == code and len(hashes) == total, "number of states")
        check(all(len(t) == 64 and len(bytes.fromhex(t)) == 32 for t in hashes), "digest syntax")
        found = [i for i, value in enumerate(hashes) if value == code]
        check(goal == found == record[key], mode + " trajectory")
    print(f"PASS  {mode} release reached at update {step} only in {total} states, control missed")
    return raw, obs


def local_model(y):
    raw, obs = trajectories("byte", 128, 145, "alternate")
    case = js("byte-space")
    meta, latents = js("byte-theta"), arrays("byte-latents")
    preds = arrays("byte-decisions")
    target = preds["base_128_byte"]
    choices = preds["base_128_letter"]
    check(len(target) == 12884 and len(choices) == 192, "byte counts")
    check((choices == y).sum() == 72, "local service agreement")
    for k, value in case.items():
        if k != "permuted":
            if k == "decoded":
                record = checkpoint(R / "byte-decoded.safetensors")
            else:
                record = checkpoint(D / "replay" / (k + ".safetensors"))
                name, step = k.split("_")
                check(h(record) == obs[name]["sha256"][int(step)], "trajectory snapshot")
            check(h(record) == value["sha256"], "recorded file")
            check((record == raw) == value["same"] == (k == "base_128"), "direct byte equality")
        if k in latents:
            z = latents[k].astype(float)
            ref = latents["base_128"].astype(float)
            check(z.shape == (1548, 128) and meta[k]["sha256"] == value["sha256"], "byte tokens")
            near(cos(ref.mean(0), z.mean(0)), value["mean"], "byte mean")
            near(cos(ref, z), value["ordered"], "byte ordered")
        a, b = preds[k + "_byte"], preds[k + "_letter"]
        check(int(np.sum(a == target)) == value["matching_bytes"], "matching bytes")
        check(int(np.sum(b == choices)) == value["matching_letters"], "matching routes")
        check(int(np.sum(b == y)) == value["matches_teacher"], "service matches")
    check(case["base_127"]["matching_bytes"] == 9006, "penultimate state")
    check(case["permuted"]["matching_bytes"] == 12884 and not case["permuted"]["same"], "symmetry")
    changed = checkpoint(R / "byte-refined.safetensors")
    code = js("refine-trace")
    check(
        code["sha256"] == h(changed) and code["target"] == h(raw) and code["steps"] == 10,
        "refinement",
    )
    new = arrays("refine-decisions")
    summary = js("refine")
    for k, count in (("initial", 5083), ("refined", 10917)):
        a, b = new[k + "_byte"], new[k + "_letter"]
        check(int(np.sum(a == target)) == summary[k]["matching_bytes"] == count, "refinement bytes")
        check(int(np.sum(b == choices)) == summary[k]["matching_letters"], "refinement routes")
    print("PASS  all 247,680 inference parameters equal at the hit, 72 of 192 service choices")
    print("PASS  3,878 changed byte decisions one update earlier and 1,967 after refinement")


def writing(rows, splits):
    raw, obs = trajectories("subject", 192, 193, "changed")
    meta = js("subject-theta")
    check(meta["sha256"] == h(raw) and meta["revision"] == REVISION, "subject descriptor")
    check(meta["decoded_sha256"] == h(checkpoint(R / "subject-decoded.safetensors")), "decoder")
    z = arrays("subject-latents")["z"]
    check(z.shape == (1548, 128) and np.isfinite(z).all(), "subject token shape")
    for key, tag in (("receiver", "base"), ("changed", "changed")):
        record = checkpoint(D / "replay" / ("subject-" + key + ".safetensors"))
        check(
            h(record) == obs[tag]["sha256"][-1] and (record == raw) == (key == "receiver"),
            "subject state",
        )
    check(obs["base"]["sha256"][0] == obs["changed"]["sha256"][0], "control initialization")
    source = lines("subjects")
    check(
        h((D / "subjects.jsonl").read_bytes()) == js("subject-model", D)["sha256"], "service file"
    )
    text = {r["rid"]: r["subject"].encode("utf-8") for r in source}
    check(len(text) == len(source) == 704, "free-text pairs")
    answers = [text[rows[i]["rid"]][:32] for i in splits["test"]]
    summary = js("subject-evaluation")
    pred = arrays("subject-predictions")
    same(pred["target"], np.frombuffer(b"".join(answers), "u1"), "answer bytes")
    same(pred["lengths"], [len(b) for b in answers], "answer lengths")
    roll = js("subject-rollouts")
    check(roll["rid"] == [rows[i]["rid"] for i in splits["test"]], "generated order")
    gold = roll["prefix_hex"]
    check(gold["service"] == [b[:12].hex() for b in answers], "service prefixes")
    for name, rec in summary["results"].items():
        check(len(gold[name]) == 192, "prefix count")
        for ref in ("service", "release"):
            n = sum(a == b for a, b in zip(gold[name], gold[ref], strict=True))
            check(rec["to_" + ref]["exact"] == n, "exact prefix count")
        if name == "nearest":
            continue
        p = pred[name + "_pred"]
        check((p == pred["target"]).sum() == rec["matching_bytes"], "teacher-forced byte")
        check((p == pred["release_pred"]).sum() == rec["matching_release_bytes"], "release byte")
        near(rec["bpb"], pred[name + "_bits"].mean(), "log loss")
    check(gold["receiver"] == gold["release"], "same 192 continuations")
    same(pred["receiver_pred"], pred["release_pred"], "reproduced decisions")
    n = summary["results"]["receiver"]["to_service"]["exact"]
    check(
        n == 0 and summary["results"]["receiver"]["matching_bytes"] == 1216, "receiver text result"
    )
    check(
        len(pred["target"]) == 5137 and summary["results"]["ngram"]["matching_bytes"] == 2430,
        "text baseline",
    )
    audit = js("subject-audit")
    tr = {text[rows[i]["rid"]][:12] for i in splits["train"]}
    check(
        sum(v[:12] in tr for v in answers) == audit["test_prefix_seen_in_training"] == 14,
        "prefix overlap",
    )
    check(
        gold["service"].count(audit["training_mode"]) == audit["modal_prefix_test_hits"] == 8,
        "constant baseline",
    )
    print(f"PASS  192 of 192 local release prefixes, {n} of 192 service prefixes")


def main():
    transport()
    rows, splits, banks, y = observations()
    heads = study(splits, banks, y)
    local_text(rows, splits, y)
    local_model(y[splits["test"]])
    native()
    triggered()
    cooperative(splits)
    writing(rows, splits)
    theta(heads, splits, banks, y)
    print("All release checks passed. Large models were not run.")


if __name__ == "__main__":
    main()
