"""Use a temporary reviewer key with the existing restricted projection study.

The key is generated in RAM, discarded immediately and has no authority outside
this example. No private key, measurement or file is transmitted.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from traffic_weights import review

from . import certify


def run():
    now = int(time.time())
    assets = {
        "features": certify.DATA / "features.npz",
        "projection": certify.DATA / "teacher.npz",
        "messages": certify.DATA / "messages.jsonl",
        "method": Path(certify.__file__),
    }
    files = {role: review.material(path) for role, path in assets.items()}
    data = certify.study()
    statement = dict(
        format=review.FORMAT,
        issued=now,
        expires=now + 3600,
        materials=files,
        test=dict(
            suite="SmolLM3 held-out routing with fixed complete hidden states",
            criterion="8-bit readout with strict unique winner for every compatible completion",
            count=data["stages"][8]["guaranteed"],
            total=data["inputs"],
            method_sha256=files["method"]["sha256"],
        ),
    )
    key = Ed25519PrivateKey.generate()
    raw = review.sign(statement, key)
    pub = key.public_key().public_bytes_raw().hex()
    valid = review.verify(raw, pub, assets)
    tamper = json.loads(raw)
    tamper["statement"]["test"]["count"] = data["inputs"]
    cases = {
        "wrong_reviewer": (
            raw,
            Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex(),
            assets,
            now,
        ),
        "expired": (raw, pub, assets, now + 3600),
        "future": (raw, pub, assets, now - 1),
        "changed_result": (json.dumps(tamper).encode(), pub, assets, now),
        "missing_role": (raw, pub, {"method": assets["method"]}, now),
        "wrong_material": (raw, pub, dict(assets, projection=assets["features"]), now),
    }
    rejected = []
    for label, arguments in cases.items():
        try:
            review.verify(*arguments)
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError(f"Control unexpectedly passed {label}")
    return dict(
        test=valid["test"], status=valid["status"], files=valid["file_count"], rejected=rejected
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = run()
    print(json.dumps(result, indent=2))
    if args.out:
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
