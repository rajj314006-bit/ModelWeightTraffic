"""Order readout refinements once using public examples, then broadcast identically."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import certify, codec, refine
from .prefix import read_n, sha


def reference():
    rows = [json.loads(s) for s in (certify.DATA / "messages.jsonl").read_text().splitlines()]
    ids = [r["rid"] for r in rows if r["split"] == "reference"]
    if len(ids) != 128 or set(ids) & {r["rid"] for r in rows if r["split"] == "test"}:
        raise ValueError("Bad reference set")
    with np.load(certify.DATA / "features.npz", allow_pickle=False) as fp:
        index = {rid: i for i, rid in enumerate(fp["rid"])}
        x = fp["h"][[index[rid] for rid in ids]]
    words = codec.words32(x)
    if not np.array_equal(codec.float32(words), x):
        raise ValueError("Expected BF16 features")
    return words


def arrange(public, words):
    prefix, serve = refine.publisher(words)
    trial = refine.client(public, prefix, serve, "adaptive")
    sequence = [j for r in trial["trace"] for j in r["blocks"]]
    return bytes(sequence + sorted(set(range(128)) - set(sequence)))


def publish(words, order):
    """Preassemble the entire suffix without seeing any private features."""
    prefix, serve = refine.publisher(words)
    plain = bytes(range(128))
    if order is None:
        fixed = plain
    elif len(order) == 128 and set(order) == set(plain):
        fixed = order
    else:
        raise ValueError("Bad permutation")
    header = b"" if order is None else fixed
    tail = b"".join(serve(fixed[i : i + 8]) for i in range(0, 128, 8))
    return prefix, header + tail


def replay(x, prefix, body, has_order):
    """Consume the published stream in order. The source receives no block IDs."""
    stream = io.BytesIO(body)
    order = read_n(stream, 128) if has_order else bytes(range(128))
    lengths = [codec.tail_size(p) for p in refine.split(prefix)]
    seen = 0

    def read_local(ids):
        nonlocal seen
        if ids != order[seen : seen + 8]:
            raise ValueError("Client requested a different order")
        seen += len(ids)
        return read_n(stream, sum(lengths[j] for j in ids))

    result = refine.client(x, prefix, read_local, order)
    for i, step in enumerate(result["trace"]):
        extra = 128 if i and has_order else 0
        step["down"] += extra
        step["up"] = 0
        step["combined"] = step["down"]
    return result


def study():
    with np.load(certify.DATA / "teacher.npz", allow_pickle=False) as archive:
        head = codec.words32(archive["w"])
    order = arrange(reference(), head)
    streams = {"natural": publish(head, None), "public": publish(head, order)}
    x, w, _ = certify.inputs()
    truth = (certify.integers(x) @ certify.integers(w).T).argmax(1)
    results = {}
    for name, (prefix, body) in streams.items():
        result = replay(x, prefix, body, name == "public")
        if any(k is not None and k != t for k, t in zip(result["decisions"], truth, strict=True)):
            raise ValueError("Wrong certificate")
        result["stream_sha256"] = sha(b"".join(prefix) + body)
        result["full_bytes"] = sum(map(len, prefix)) + len(body)
        results[name] = result
    return dict(reference_rows=128, test_rows=len(x), order=list(order), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = study()
    for name, result in data["results"].items():
        print(name, [(v["down"], v["certified"]) for v in result["trace"]])
    if args.out:
        with args.out.open("x") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
