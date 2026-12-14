"""Send the two request-text-only heads through Theta-3B as standalone modules.

Different backbones define different coordinates. Only compare a head with
its own permuted copy, its own reconstruction, or outputs on common prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from evaluate import cosine, npz, savejson
from fit import ROOT, events, normalize, ordered_fit, permute
from messages import messages


def states(data, results):
    rows = messages()
    labels = events(data, "base")
    ids = [r["rid"] for r in rows]
    assert ids == [e.feature_key for e in labels]
    y = np.asarray([e.answer for e in labels])
    i = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train"])
    j = np.asarray([i for i, r in enumerate(rows) if r["split"] == "test"])
    model = {}
    for name, source, file, key in [
        ("mini", "independent", "independent_heads", "fit_ABCD"),
        ("qwen", "qwen", "independent-qwen", "head"),
    ]:
        fx = npz(data / f"{source}.npz")
        assert fx["rid"].tolist() == ids
        x = normalize(fx["x"])
        w = ordered_fit(x, y, i)
        assert np.array_equal(w, npz(results / f"{file}.npz")[key])
        model[name] = dict(w=w, x=x[j], truth=y[j])
    return model


def identify(w):
    h = hashlib.sha256(b"application-head-v1\0classifier.weight\0")
    h.update(np.asarray(w.shape, dtype="<i8").tobytes())
    h.update(w.astype("<f4", copy=False).tobytes(order="C"))
    return h.hexdigest()


def encode(model, path, results, threads):
    import torch
    from theta.pipeline_weight_space import EncodedModel

    from encode import REV, load

    pipe = load(path, threads)
    content = {}
    meta = {}
    for k, info in model.items():
        for code in ["ABCD", "BCDA"]:
            name = k + "_" + code
            w = permute(info["w"], code)
            net = torch.nn.Module()
            net.classifier = torch.nn.Linear(w.shape[1], 4, bias=False)
            with torch.inference_mode():
                net.classifier.weight.copy_(torch.from_numpy(w))
                tic = time.monotonic()
                obj = pipe.encode(net.eval(), batch_size=1)
                window = pipe.prepare_state(obj.state_dict)
                assert len(window) == 1
                mask = window[0].mask
                assert mask.sum() == w.size and torch.equal(
                    window[0].tokens[mask], net.classifier.weight.flatten()
                )
                valid = mask.any(-1)
                z = obj.latents[0][valid].cpu().float()
                assert z.shape == (4 * ((w.shape[1] + 255) // 256), 128) and torch.isfinite(z).all()
                content[name] = z.numpy()
                m = dict(
                    sha256=identify(w),
                    revision=REV,
                    seconds=time.monotonic() - tic,
                    key="classifier.weight",
                    head=list(w.shape),
                    latent=list(z.shape),
                    weights=w.size,
                )
                if code == "ABCD":
                    start = time.monotonic()
                    blank = {key: torch.zeros_like(a) for key, a in obj.state_dict.items()}
                    u = pipe.decode(
                        EncodedModel(latents=obj.latents, state_dict=blank), batch_size=1
                    )
                    decoded = u.state_dict["classifier.weight"].cpu().float()
                    assert torch.isfinite(decoded).all()
                    content[k + "_decoded"] = decoded.numpy()
                    m["decode_seconds"] = time.monotonic() - start
                meta[name] = m
                print(name, m, flush=True)
    np.savez_compressed(results / "text-theta.npz", **content)
    savejson(results / "text-theta.json", meta)


def run(data=ROOT / "data", results=ROOT / "results", model_root=None, threads=4):
    model = states(data, results)
    if model_root:
        encode(model, model_root, results, threads)
    meta = json.loads((results / "text-theta.json").read_text())
    a = npz(results / "text-theta.npz")
    report = {}
    for k, row in model.items():
        w = row["w"]
        x = row["x"]
        y = row["truth"]
        r = permute(w, "BCDA")
        u = a[k + "_decoded"]
        first = k + "_ABCD"
        second = k + "_BCDA"
        assert identify(w) == meta[first]["sha256"] and identify(r) == meta[second]["sha256"]
        z, g = a[first].astype(float), a[second].astype(float)
        pred = (x @ w.T).argmax(1)
        changed = (x @ r.T).argmax(1)
        restored = (x @ u.T).argmax(1)
        report[k] = dict(
            n=len(y),
            shape=w.shape,
            latent=z.shape,
            baseline=(pred == y).sum(),
            rotated_matches=(pred == changed).sum(),
            rotated_mean=cosine(z.mean(0), g.mean(0)),
            rotated_ordered=cosine(z, g),
            rotated_raw=cosine(w, r),
            decoded_matches=(pred == restored).sum(),
            decoded_teacher_matches=(restored == y).sum(),
            raw_to_decoded=cosine(w, u),
            relative_l2=np.linalg.norm(w - u) / np.linalg.norm(w),
        )
        print(k, report[k])
    savejson(results / "text-space.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--model", type=Path, help="Local theta-3B directory. Omit to analyze the cache."
    )
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    run(a.data, a.results, a.model, a.threads)
