"""Release builder. Independently commit an exact target before the replay."""

import argparse
import json
import time
from pathlib import Path

from byte_model import BATCH, EPOCHS, SEED, STEPS, Trainer, manifest, save_checkpoint, settings
from fit import ROOT, events, order_train
from messages import messages


def training_rows():
    source = messages()
    train = [i for i, r in enumerate(source) if r["split"] == "train"]
    return [source[i] for i in order_train(train, 0)]


def release(data=ROOT / "data", out=ROOT / "results"):
    settings()
    t0 = time.monotonic()
    labels = {e.feature_key: e.answer for e in events(data, "base")}
    train = [(r["text"], labels[r["rid"]]) for r in training_rows()]
    learner = Trainer(SEED)
    for epoch in range(EPOCHS):
        for start in range(0, len(train), BATCH):
            learner.update(train[start : start + BATCH])
        print(
            "Reference epoch",
            epoch + 1,
            "step",
            learner.steps,
            "in",
            round(time.monotonic() - t0, 1),
            "seconds",
            flush=True,
        )
    if learner.steps != STEPS:
        raise ValueError("program")
    result = manifest(learner.net)
    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(learner.net, out / "byte-target.safetensors")
    (out / "byte-release.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    a = p.parse_args()
    release(a.data, a.out)
