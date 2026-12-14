"""Pack the in-memory browser request fixture and exact BF16 features.

Run from the lab directory with Python and NumPy. Browser labels are hard
decisions. The feature bank comes from the privileged shared-backbone arm.
No teacher output weights are packaged here.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fit import SEED, SIZES, inputs, order_train
from traffic import LABELS, request


def stream_data(data=ROOT / "data"):
    rows, _, y, parts = inputs(data)
    order = order_train(parts["train"], 0)
    both = np.concatenate((order, parts["test"]))
    with np.load(data / "features.npz", allow_pickle=False) as f:
        feat = f["h"][both].astype("<f4")
    assert feat.shape == (704, 2048) and np.isfinite(feat).all()
    word = feat.view("<u4")
    assert np.all((word & 65535) == 0)
    src = (word >> 16).astype("<u2").tobytes()
    indices = {
        str(n): "".join(
            LABELS[v] for v in np.random.default_rng(SEED + n).permutation(y[order[:n]])
        )
        for n in SIZES
    }
    return dict(
        sha256=hashlib.sha256(src).hexdigest(),
        bf16=base64.b64encode(src).decode("ascii"),
        requests=[request(rows[i]).decode("ascii") for i in order],
        answers="".join(LABELS[v] for v in y[order]),
        shuffled=indices,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    a = parser.parse_args()
    with a.destination.open("x") as f:
        json.dump(stream_data(), f, separators=(",", ":"))
