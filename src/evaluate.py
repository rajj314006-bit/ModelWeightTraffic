"""Evaluate behavior without fitting on test cases. CPU only.

Use threat-appropriate language. A high held-out agreement measures shared
decisions in this mix of inputs, not whether a particular binary was loaded.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from fit import (
    LABELS,
    LAMBDA,
    ROOT,
    SEED,
    SIZES,
    digest,
    inputs,
    normalize,
    order_train,
    ordered_fit,
    permute,
)


def savejson(path, obj):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)

    path.write_text(json.dumps(obj, default=convert, indent=2, allow_nan=False) + "\n")


def npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def cosine(a, b):
    return float(normalize(a.ravel()) @ normalize(b.ravel()))


def confusion(y, p):
    c = np.zeros((4, 4), dtype=int)
    np.add.at(c, (y, p), 1)
    return c


def cm_stats(y, p):
    c = confusion(y, p)
    sel = c.sum(axis=1) > 0
    return dict(
        matches=int(np.trace(c)),
        n=int(c.sum()),
        agreement=float(np.trace(c) / c.sum()),
        macro_recall=float(np.mean(np.diag(c)[sel] / c.sum(axis=1)[sel])),
        actual=c.sum(axis=1),
        predicted=c.sum(axis=0),
        matrix=c,
    )


def interval(a):
    return [float(t) for t in np.quantile(a, [0.025, 0.975])]


def bootstrap(rows, ix, repeats=20000):
    """Resample intent clusters within each designed topic, keep all 4 phrasings."""
    rng = np.random.default_rng(SEED + 725)
    clusters = []
    draws = []
    for q in dict.fromkeys(rows[i]["audit"] for i in ix):
        js = [j for j, i in enumerate(ix) if rows[i]["audit"] == q]
        g = {}
        for j in js:
            g.setdefault(rows[ix[j]]["intent"], []).append(j)
        assert all(len(grp) == 4 for grp in g.values())
        n = len(g)
        draws.append(rng.integers(len(clusters), len(clusters) + n, size=(repeats, n)))
        clusters.extend(g.values())
    groups = np.asarray(clusters)
    samples = np.column_stack(draws)

    def calc(values):
        values = np.array(values, dtype="float64")
        assert values.shape == (len(ix),)
        return interval(values[groups].mean(1)[samples].mean(1))

    return calc


def lexical(rows, tr, y):
    """Character TF-IDF n-gram ridge. Learn vocabulary and IDF on the train fold."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), norm="l2", dtype=np.float64)
    a = v.fit_transform([rows[i]["text"] for i in tr])
    b = v.transform([r["text"] for r in rows])
    f = (b @ a.T).toarray()
    z = np.linalg.solve((a @ a.T).toarray() + LAMBDA * np.eye(len(tr)), np.eye(4)[y[tr]] - 0.25)
    return (f @ z).argmax(1), len(v.vocabulary_)


def null_shuffle(x, y, tr, te, repeats=1999):
    """Block-permute train labels by intent, preserving all four surface variants."""
    rng = np.random.default_rng(SEED + 196)
    A = x[tr] @ x[tr].T + LAMBDA * np.eye(len(tr))
    M = np.linalg.solve(A, x[tr] @ x[te].T).T

    def score(labels):
        t = (np.eye(4)[labels] - 0.25).transpose(1, 0, 2).reshape(len(tr), -1)
        pred = (M @ t).reshape(len(te), len(labels), 4).argmax(-1)
        return (pred == y[te, None]).sum(0)

    observed = int(score(y[tr][None])[0])
    blocks = y[tr].reshape(-1, 4)
    null = []
    for k in range(0, repeats, 64):
        trials = np.stack(
            [rng.permutation(blocks, axis=0).ravel() for _ in range(min(64, repeats - k))]
        )
        null.extend(score(trials).tolist())
    extreme = sum(n >= observed for n in null)
    return dict(
        repetitions=repeats,
        observed=observed,
        exceedances=extreme,
        p_value=(extreme + 1) / (repeats + 1),
        mean=float(np.mean(null) / len(te)),
        interval=interval(np.asarray(null) / len(te)),
        max=max(null),
        counts=null,
    )


def sensitivity(x, z, y, p, repeat=64):
    train, test = p["train"], p["test"]
    out = []
    for trial in range(repeat):
        order = order_train(train, trial)
        for n in SIZES:
            ix = order[:n]
            a = ordered_fit(x, y, ix)
            b = ordered_fit(z, y, ix)
            out.append(
                dict(
                    trial=trial,
                    n=n,
                    shared=int(((x[test] @ a.T).argmax(1) == y[test]).sum()),
                    independent=int(((z[test] @ b.T).argmax(1) == y[test]).sum()),
                )
            )
    return out


def underdetermined(x, p, w):
    """Project onto the training row space. No held-out labels enter this construction."""
    tr = p["train"]
    u = np.asarray(w, dtype="float64")
    q, _ = np.linalg.qr(x[tr].T, mode="reduced")
    proj = (u @ q) @ q.T
    rng = np.random.default_rng(SEED + 17)
    random = rng.normal(size=u.shape)
    null = random - (random @ q) @ q.T
    # Scale the independent perturbation to 3x the native head's Frobenius norm.
    twin = u + 3 * np.linalg.norm(u) * null / np.linalg.norm(null)
    rank = int(np.linalg.matrix_rank(x[tr]))
    result = {"rank": rank, "features": x.shape[1], "free_per_row": x.shape[1] - rank}
    for key, other in [("min_norm", proj), ("null_perturbation", twin)]:
        comp = dict(weight_cos=cosine(u, other))
        for split, ix in p.items():
            a = x[ix] @ u.T
            b = x[ix] @ other.T
            comp[split] = dict(
                max_logit_delta=float(np.abs(a - b).max()),
                decision_flips=int(np.count_nonzero(a.argmax(1) != b.argmax(1))),
            )
        result[key] = comp
    return result


def change(x, y, p, heads):
    result = []
    for cut in [256, 272, 288, 304, 320, 384, 448, 512]:
        for scope in ("recent", "all"):
            w = heads[f"change_{scope}_{cut}"]
            ix = p["test"]
            pred = (x[ix] @ w.T).argmax(1)
            result.append(
                dict(
                    cut=cut,
                    scope=scope,
                    to_old=int((pred == y[ix]).sum()),
                    to_new=int((pred == (y[ix] + 1) % 4).sum()),
                    n=len(ix),
                )
            )
    return result


def run(data=ROOT / "data", results=ROOT / "results", repeats=1999, orders=64):
    rows, x, y, p = inputs(data)
    train, ref, test, mixed = [p[k] for k in ("train", "reference", "test", "mixed")]
    for a, b in itertools.combinations(p.values(), 2):
        for key in ("intent", "text", "rid"):
            assert not set(rows[i][key] for i in a) & set(rows[i][key] for i in b)
    heads = npz(results / "heads.npz")
    ids = npz(data / "independent.npz")
    assert ids["rid"].tolist() == [r["rid"] for r in rows]
    z = normalize(ids["x"])
    teacher = heads["native_ABCD"]
    assert np.array_equal(y, (x @ teacher.T).argmax(1))
    truth = np.array([-1 if r["audit"] is None else LABELS.index(r["audit"]) for r in rows])
    mini = ordered_fit(z, y, train)
    mini_ref = ordered_fit(z, y, ref)
    pred = {
        "shared": (x @ heads["fit_ABCD"].T).argmax(1),
        "teacher": y,
        "reference": (x @ heads["ref_ABCD"].T).argmax(1),
        "independent": (z @ mini.T).argmax(1),
        "mode": np.full(len(x), np.bincount(y[train]).argmax()),
        "shuffle": (x @ heads["s0_512_null"].T).argmax(1),
    }
    pred["lexical"], nf = lexical(rows, train, y)
    score = {}
    pairs = {}
    for split, ix in [("test", test), ("mixed", mixed)]:
        boot = bootstrap(rows, ix)
        block = {}
        for k, v in pred.items():
            m = cm_stats(y[ix], v[ix])
            m["agreement_ci"] = boot(v[ix] == y[ix])
            if split == "test":
                m["audit"] = cm_stats(truth[ix], v[ix])
                m["audit_ci"] = boot(v[ix] == truth[ix])
            block[k] = m
        score[split] = block
        pairs[split] = {}
        for a, b in [
            ("shared", "independent"),
            ("independent", "lexical"),
            ("shared", "mode"),
            ("independent", "mode"),
        ]:
            delta = (pred[a][ix] == y[ix]).astype(float) - (pred[b][ix] == y[ix]).astype(float)
            pairs[split][a + "-" + b] = dict(delta=delta.mean(), interval=boot(delta))
    outputs = {k: v for k, v in pred.items()}
    order = order_train(train, 0)
    zz = {"fit_ABCD": mini, "ref_ABCD": mini_ref}
    growth = []
    for n in SIZES:
        ix = order[:n]
        shared = heads[f"s0_{n}_ABCD"]
        independent = ordered_fit(z, y, ix)
        zz[f"s0_{n}_ABCD"] = independent
        dual = {
            "shared": (x @ shared.T).argmax(1),
            "independent": (z @ independent.T).argmax(1),
            "shuffle": (x @ heads[f"s0_{n}_null"].T).argmax(1),
        }
        for tag, v in dual.items():
            outputs[f"{tag}_{n}"] = v
        growth.append(
            dict(
                events=n,
                **{k: int(np.count_nonzero(v[test] == y[test])) for k, v in dual.items()},
                raw_cos=cosine(teacher, shared),
                centered_cos=cosine(teacher - teacher.mean(0), shared),
                reference_cos=cosine(heads["ref_ABCD"], shared),
                ref_logit_cos=cosine(x[ref] @ (teacher - teacher.mean(0)).T, x[ref] @ shared.T),
                digest_match=digest(teacher) == digest(shared),
            )
        )
    for code in ["fit", "ref"]:
        for mapping in ("BACD", "BCDA"):
            zz[f"{code}_{mapping}"] = permute(zz[f"{code}_ABCD"], mapping)
    for key in [
        "native_centered",
        "native_shifted",
        "native_scaled",
        "native_BCDA",
        "fit_BCDA",
        "fit_BACD",
    ]:
        outputs[key] = (x @ heads[key].T).argmax(1)
    np.savez_compressed(results / "independent_heads.npz", **zz)
    np.savez_compressed(results / "decisions.npz", **outputs)
    control = null_shuffle(x, y, train, test, repeats=repeats)
    assert control["observed"] == score["test"]["shared"]["matches"]
    savejson(results / "shuffle.json", control.pop("counts"))
    sweeps = sensitivity(x, z, y, p, orders)
    order_summary = []
    for n in SIZES:
        item = dict(n=n)
        for method in ("shared", "independent"):
            a = np.asarray([r[method] for r in sweeps if r["n"] == n]) / len(test)
            item[method] = dict(
                median=np.median(a),
                min=a.min(),
                max=a.max(),
                p05=np.quantile(a, 0.05),
                p95=np.quantile(a, 0.95),
            )
        order_summary.append(item)
    savejson(results / "sensitivity.json", sweeps)
    # Structural counterexamples use the true head, never enter training.
    report = dict(
        lexical_features=nf,
        counts={k: len(v) for k, v in p.items()},
        scores=score,
        paired=pairs,
        trajectory=growth,
        orders=orders,
        order_summary=order_summary,
        shuffle=control,
        change=change(x, y, p, heads),
        nonidentification=underdetermined(x, p, teacher),
    )
    savejson(results / "behavior.json", report)
    print("test agreements:", {k: m["matches"] for k, m in score["test"].items()})
    print("null:", control, "nullspace:", report["nonidentification"])
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.data, a.results)
