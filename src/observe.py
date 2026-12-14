"""Observe a complete local model forming, given a deterministic recipe.

The observer reads a published SHA-256 and an ordered stream, never the
target weights. Every digest is checked before held-out scoring. In the
first pass, updates occur as soon as 32 valid pairs have arrived.
"""

from __future__ import annotations

import argparse
import hmac
import json
import time
from pathlib import Path

from build_byte import training_rows
from byte_model import (
    BATCH,
    CHECKS,
    EPOCHS,
    EXTRA,
    SEED,
    STEPS,
    Trainer,
    fingerprint,
    save_checkpoint,
    settings,
)
from fit import ROOT, events
from traffic import LABELS, replay


def observe(
    data=ROOT / "data",
    reference=ROOT / "results/byte-release.json",
    *,
    cache=None,
    changed_seed=False,
    https=True,
    verbose=True,
    on_match=None,
):
    settings()
    published = json.loads(reference.read_text())
    target = published["sha256"]
    if published["program"] != "bytelm-f32-v1" or len(bytes.fromhex(target)) != 32:
        raise ValueError("invalid reference")
    tag = "alternate" if changed_seed else "base"
    if cache is not None:
        cache.mkdir(exist_ok=True, parents=True)
    order = training_rows()
    lookup = {r["rid"]: r["text"] for r in order}
    # This map stays on the synthetic service side of the fixture.
    replies = {
        e.feature_key: LABELS[e.answer] for e in events(data, "base") if e.feature_key in lookup
    }
    saved = []
    history = []
    hits = []
    tic = time.monotonic()
    seed = SEED + int(changed_seed)
    learner = Trainer(seed)

    def commit():
        step = learner.steps
        digest = fingerprint(learner.net.state_dict())
        hit = hmac.compare_digest(target, digest)
        history.append(digest)
        if hit:
            hits.append(step)
            if on_match is not None:
                on_match(step, learner.net)
        if cache is not None and ((not changed_seed and step in CHECKS) or step == STEPS):
            save_checkpoint(learner.net, cache / f"{tag}_{step:03d}.safetensors")
        if verbose and (hit or step in CHECKS):
            print(
                f"update {step:3d}   {digest[:16]}...   {'EXACT TARGET' if hit else 'different'}",
                flush=True,
            )

    def on_event(e):
        if e.sequence != len(saved):
            raise ValueError("out of order")
        saved.append((lookup[e.feature_key], e.answer))
        if len(saved) % BATCH == 0:
            learner.update(saved[-BATCH:])
            commit()

    commit()
    replay(order, replies, https=https, on_event=on_event, timeout=120)
    if len(saved) != 512:
        raise ValueError("incomplete")
    for _ in range(1, EPOCHS + EXTRA):
        for start in range(0, len(saved), BATCH):
            learner.update(saved[start : start + BATCH])
            commit()
    return dict(
        mode=tag,
        seed=seed,
        transport="TLS 1.3 loopback" if https else "in memory",
        target=target,
        events=len(saved),
        passes=EPOCHS + EXTRA,
        updates=learner.steps,
        checked=len(history),
        exact_steps=hits,
        wall_seconds=time.monotonic() - tic,
        sha256=history,
    )


def run(data=ROOT / "data", out=ROOT / "results", cache=ROOT / ".cache" / "bytes", https=True):
    records = {}
    for changed in [False, True]:
        r = observe(data, out / "byte-release.json", cache=cache, https=https, changed_seed=changed)
        records[r["mode"]] = r
    (out / "byte-observed.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory", action="store_true")
    p.add_argument("--cache", type=Path, default=ROOT / ".cache" / "bytes")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.data, a.results, a.cache, not a.memory)
