"""Form a local four-class head from approved events on a fixed feature basis."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from messages import messages
from traffic import LABELS, Event

ROOT = Path(__file__).resolve().parents[1]
SIZES = (8, 16, 32, 64, 128, 256, 512)
SEED = 20261213
LAMBDA = 0.1
POLICIES = ["".join(x) for x in itertools.permutations(LABELS)]
SELECT = ("ABCD", "BACD", "BCDA")
# The first 4 permutations of the event order have Theta trajectories. Other
# shuffles for behavioral sensitivity use the inexpensive closed-form fit.
NTRAJ = 4


def normalize(a):
    a = np.asarray(a, dtype=np.float64)
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("invalid vectors")
    return a / norms


def events(data, name):
    if name not in {"base", "rotate"}:
        raise ValueError("unknown series")
    rec = [Event(**json.loads(line)) for line in (data / f"{name}.jsonl").read_text().splitlines()]
    if len(rec) != len({e.feature_key for e in rec}) or any(
        type(e.answer) is not int
        or not 0 <= e.answer < 4
        or type(e.sequence) is not int
        or e.sequence != i
        for i, e in enumerate(rec)
    ):
        raise ValueError("event sequence or class")
    return rec


def inputs(data=ROOT / "data"):
    rows = messages()
    ids = [r["rid"] for r in rows]
    with np.load(data / "features.npz", allow_pickle=False) as z:
        if ids != z["rid"].tolist():
            raise ValueError("feature key mismatch")
        h = z["h"]
    if h.shape != (len(ids), 2048):
        raise ValueError("hidden shape")
    series = []
    for stream in ("base", "rotate"):
        rec = events(data, stream)
        if ids != [e.feature_key for e in rec]:
            raise ValueError("unmatched features")
        series.append(np.array([e.answer for e in rec]))
    y, yr = series
    if not np.array_equal(yr, (y + 1) % 4):
        raise ValueError("control mismatch")
    part = {
        sp: np.array([i for i, r in enumerate(rows) if r["split"] == sp])
        for sp in ("train", "reference", "test", "mixed")
    }
    return rows, normalize(h), y, part


def ridge(x, y, lam=LAMBDA):
    """Dual ridge solve. Inputs are unit-normalized hidden vectors, never logits."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("bad inputs")
    if y.dtype.kind not in "iu" or np.any((y < 0) | (y > 3)) or not 0 < lam < np.inf:
        raise ValueError("bad class or penalty")
    target = np.eye(4, dtype="float64")[y] - 0.25
    dual = np.linalg.solve(x @ x.T + lam * np.eye(len(x)), target)
    return (dual.T @ x).astype("<f4")


def ordered_fit(x, y, idx, permuted=None):
    # Unique IDs map to a fixed feature-bank order. Canonical ordering controls
    # floating point drift. A production implementation can use sufficient stats.
    idx = np.asarray(idx)
    j = np.argsort(idx)
    labels = y[idx] if permuted is None else np.asarray(permuted)
    return ridge(x[idx[j]], labels[j])


def permute(w, order):
    if order not in POLICIES:
        raise ValueError("mapping is not a permutation")
    return w[np.argsort(list(order))].copy()


def digest(w):
    w = np.asarray(w, dtype="<f4", order="C")
    if w.shape != (4, 2048) or not np.isfinite(w).all():
        raise ValueError("invalid head")
    return hashlib.sha256(
        b"head-v1\0score.weight\0little-f32\x004x2048\0ABCD\0" + w.tobytes()
    ).hexdigest()


def order_train(train, trial):
    return np.random.default_rng(SEED + trial).permutation(train)


def create(data=ROOT / "data", results=ROOT / "results"):
    rows, x, y, p = inputs(data)
    tr, ref = p["train"], p["reference"]
    assert set(tr).isdisjoint(ref)
    # Neither audit labels nor test/mixed responses are used by either solve.
    base = ordered_fit(x, y, tr)
    proto = ordered_fit(x, y, ref)
    heads = {"fit_ABCD": base, "ref_ABCD": proto}
    for trial in range(NTRAJ):
        order = order_train(tr, trial)
        for n in SIZES:
            ix = order[:n]
            w = ordered_fit(x, y, ix)
            rng = np.random.default_rng(SEED + 1000 * trial + n)
            shuffled = ordered_fit(x, y, ix, rng.permutation(y[ix]))
            for policy in SELECT:
                heads[f"s{trial}_{n}_{policy}"] = permute(w, policy)
            heads[f"s{trial}_{n}_null"] = shuffled
    # Teacher weights are read ONCE for the white-box control after fitting.
    with np.load(data / "teacher.npz", allow_pickle=False) as z:
        truth = z["w"]
        if not np.array_equal(y, z["logits"].argmax(1)):
            raise ValueError("replay mismatch")
    heads["native_ABCD"] = truth
    heads["native_centered"] = truth - truth.mean(0)
    # Adding the same vector to every row changes all four logits equally.
    delta = (
        np.random.default_rng(SEED + 59).normal(0, truth.std(), (1, truth.shape[1])).astype("<f4")
    )
    heads["native_shifted"] = truth + delta
    heads["native_scaled"] = truth * 2
    heads["random"] = (
        np.random.default_rng(SEED + 61).normal(0, truth.std(), truth.shape).astype("<f4")
    )
    for code, w in [("fit", base), ("ref", proto), ("native", truth)]:
        for policy in POLICIES:
            heads[f"{code}_{policy}"] = permute(w, policy)
    # Real second stream must agree with the algebraic remapping.
    rotated = np.array([e.answer for e in events(data, "rotate")])
    assert np.allclose(ordered_fit(x, rotated, tr), heads["fit_BCDA"], rtol=1e-6, atol=1e-8)
    assert digest(base) == digest(heads["s0_512_ABCD"])
    # Multiple independent label shuffles preserve the exact marginal counts.
    for i in range(24):
        heads[f"null_{i:02d}"] = ordered_fit(
            x, y, tr, np.random.default_rng(SEED + 4096 + i).permutation(y[tr])
        )
    # A change of policy halfway through the observation stream. The rolling
    # candidate only sees the last 64 messages available at each cut.
    order = order_train(tr, 0)
    stream = np.concatenate((y[order[:256]], rotated[order[256:]]))
    for n in (256, 272, 288, 304, 320, 384, 448, 512):
        for scope, s in [("recent", n - 64), ("all", 0)]:
            heads[f"change_{scope}_{n}"] = ordered_fit(x, y, order[s:n], stream[s:n])
    results.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(results / "heads.npz", **heads)
    records = {name: digest(w) for name, w in heads.items()}
    (results / "digests.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    print(len(heads), "checkpoints,", len(set(records.values())), "unique digests")
    return heads


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    create(a.data, a.results)
