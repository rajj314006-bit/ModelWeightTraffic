"""Positive and negative controls for explicit, known artifact delivery.

The only network action here is a GET from the private loopback fixture.
The trust anchor is provisioned separately, never taken from received bytes.
No pickle, dynamic code, endpoint selection or generic file serving.
"""

import hmac
import io
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save

from fit import ROOT, digest
from traffic import loopback

MAX = 64 * 1024


@dataclass(frozen=True)
class Manifest:
    size: int
    sha256: str
    canonical: str


def package(w, note=None):
    return save(
        {"score.weight": np.ascontiguousarray(w, dtype="<f4")},
        metadata={"note": note} if note is not None else None,
    )


def verify(stream, expected, chunk=997):
    if not 0 < expected.size <= MAX or not 1 <= chunk <= MAX:
        raise ValueError("limit")
    body = bytearray()
    h = sha256()
    blocks = 0
    while len(body) <= expected.size:
        b = stream.read(min(chunk, 1 + expected.size - len(body)))
        if not b:
            break
        h.update(b)
        body.extend(b)
        blocks += 1
    size = len(body)
    result = {"bytes": size, "blocks": blocks, "parsed": False, "state": "incomplete"}
    if size < expected.size:
        return result
    if size != expected.size or not hmac.compare_digest(h.hexdigest(), expected.sha256):
        return dict(result, state="mismatch")
    # Approved hash, bounded bytes, restricted schema.
    try:
        arrays = load(bytes(body))
        if set(arrays) != {"score.weight"}:
            return dict(result, state="invalid schema")
        w = arrays["score.weight"]
        if w.dtype != np.dtype("<f4") or w.shape != (4, 2048) or not np.isfinite(w).all():
            return dict(result, state="invalid schema")
    except Exception:
        return dict(result, state="invalid schema")
    outcome = "match" if hmac.compare_digest(digest(w), expected.canonical) else "wrong tensor"
    return dict(result, parsed=True, state=outcome)


def run(results=ROOT / "results", https=True):
    with np.load(results / "heads.npz", allow_pickle=False) as heads:
        w = heads["fit_ABCD"]
    blob = package(w)
    # This fixture creates its reference on the trusted producer side. In a
    # deployment, provision a signed manifest via the owner's release process.
    man = Manifest(len(blob), sha256(blob).hexdigest(), digest(w))
    if https:
        with loopback([], {}, blob) as conn:
            conn.request("GET", "/fixture/head")
            r = conn.getresponse()
            assert r.status == 200 and r.getheader("Content-Type") == "application/octet-stream"
            positive = verify(r, man)
    else:
        positive = verify(io.BytesIO(blob), man)
    flipped = bytearray(blob)
    flipped[-1] ^= 1
    cases = {
        "delivered": positive,
        "one_bit": verify(io.BytesIO(flipped), man),
        "prefix": verify(io.BytesIO(blob[:-13]), man),
        "extended": verify(io.BytesIO(blob + b"!"), man),
    }
    alt = package(w, "same tensors, alternative serialization")
    other = Manifest(len(alt), sha256(alt).hexdigest(), man.canonical)
    cases["other_packaging"] = verify(io.BytesIO(alt), man)
    cases["separately_approved_packaging"] = verify(io.BytesIO(alt), other)
    assert [v["state"] for v in cases.values()] == [
        "match",
        "mismatch",
        "incomplete",
        "mismatch",
        "mismatch",
        "match",
    ]
    assert man.sha256 != other.sha256 and other.canonical == man.canonical
    report = {
        "transport": "loopback HTTP over TLS 1.3" if https else "in memory",
        "scope": "one locally trained four-output head only",
        "trusted_manifest": asdict(man),
        "also_trusted": asdict(other),
        "tests": cases,
    }
    (results / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory", action="store_true")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.results, https=not a.memory)
