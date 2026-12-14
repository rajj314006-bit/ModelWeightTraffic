"""Same token weights, different system prompt. This is a fresh inference run."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evaluate import bootstrap, cm_stats, cosine, npz, savejson
from fit import ROOT, digest, inputs, normalize, ordered_fit
from traffic import LABELS, compact, replay


def cka(a, b):
    # Linear centered kernel alignment on observations. Biased finite-sample
    # estimator used descriptively, with a row-shuffled reference.
    A = a.astype(np.float64) - np.mean(a, 0, dtype=np.float64)
    B = b.astype(np.float64) - np.mean(b, 0, dtype=np.float64)
    return cosine(A @ A.T, B @ B.T)


def run(data=ROOT / "data", results=ROOT / "results", https=True):
    rows, x, y, parts = inputs(data)
    rids = [r["rid"] for r in rows]
    alt = data / "alternate"
    hp = npz(alt / "features.npz")
    t = npz(alt / "teacher.npz")
    assert t["rid"].tolist() == hp["rid"].tolist() == rids
    original = npz(data / "teacher.npz")
    ho = npz(data / "features.npz")["h"]
    assert digest(t["w"]) == digest(original["w"]) and np.array_equal(t["w"], original["w"])
    a = np.array([t["logits"][i].argmax() for i in range(len(rows))])
    reply = {k: LABELS[v] for k, v in zip(rids, a, strict=True)}
    stream, sizes = replay(rows, reply, https=https)
    (alt / "base.jsonl").write_bytes(b"".join(compact(asdict(e)) + b"\n" for e in stream))
    ya = np.array([e.answer for e in stream])
    assert np.array_equal(ya, a)
    xp = normalize(hp["h"])
    assert np.array_equal(ya, (xp @ t["w"].T).argmax(1))
    tr = parts["train"]
    zi = normalize(npz(data / "independent.npz")["x"])
    w_own = ordered_fit(xp, ya, tr)
    w_orig = ordered_fit(x, ya, tr)
    w_mini = ordered_fit(zi, ya, tr)
    w_old = ordered_fit(x, y, tr)
    heads = {
        "new_prompt_new_features": w_own,
        "new_prompt_frozen_old_features": w_orig,
        "new_prompt_independent": w_mini,
    }
    np.savez_compressed(results / "alternate_heads.npz", **heads)
    answer = {
        "native_new": ya,
        "unchanged_service": y,
        "expected_rotation": (y + 1) % 4,
        "adapted_with_new_features": (xp @ w_own.T).argmax(1),
        "adapted_with_old_features": (x @ w_orig.T).argmax(1),
        "adapted_with_independent": (zi @ w_mini.T).argmax(1),
        "old_head_new_features": (xp @ w_old.T).argmax(1),
    }
    np.savez_compressed(results / "alternate_decisions.npz", **answer)
    summary = dict(
        total=len(rows),
        transport="TLSv1.3 loopback" if https else "memory",
        readout_sha256=digest(t["w"]),
        same_head=True,
        features=dict(old=w_old.shape, new=w_own.shape),
        prompt_original=json.loads((data / "model.json").read_text())["prompt"],
        prompt_new=json.loads((alt / "model.json").read_text())["prompt"],
        compared_to_new={},
        test={},
        changed_total=int((ya != y).sum()),
        raw_shadow_cosines=dict(old_basis=cosine(w_orig, w_old), new_basis=cosine(w_own, w_old)),
    )
    rng = np.random.default_rng(930)
    for sp in ("test", "mixed"):
        ix = parts[sp]
        q = ho[ix]
        d = hp["h"][ix]
        boot = bootstrap(rows, ix)
        summary["compared_to_new"][sp] = {
            name: dict(
                matches=int(np.sum(val[ix] == ya[ix])),
                n=len(ix),
                agreement_ci=boot(val[ix] == ya[ix]),
            )
            for name, val in answer.items()
        }
        summary[sp] = dict(
            n=len(ix),
            changed=int((y[ix] != ya[ix]).sum()),
            followed_rotation=int(((y[ix] + 1) % 4 == ya[ix]).sum()),
            old_vs_new=cm_stats(y[ix], ya[ix]),
            linear_cka=cka(q, d),
            shuffled_cka=cka(q, rng.permutation(d)),
            mean_input_cosine=float(np.mean(np.sum(x[ix] * xp[ix], 1))),
        )
        if sp == "test":
            labels = np.array([(LABELS.index(rows[i]["audit"]) + 1) % 4 for i in ix])
            summary[sp]["audit"] = cm_stats(labels, ya[ix])
    savejson(results / "prompt.json", summary)
    print(summary["test"])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--memory", action="store_true")
    a = p.parse_args()
    run(a.data, a.results, https=not a.memory)
