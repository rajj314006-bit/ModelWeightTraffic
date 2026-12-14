"""Request bounded precision refinements for a known four-row projection.

This is a byte-accounted local exchange with an honest simulated publisher.
Nothing inferred about hidden states or whole-model behavior carries over.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import certify, codec
from .prefix import sha


def split(prefix):
    """A block's location and refinement length are already known at 8 bits."""
    if len(prefix) != 3:
        raise ValueError("Need the 8-bit prefix")
    blocks = len(prefix[0]) // 34
    if blocks != 128 or any(
        len(p) != blocks * n for p, n in zip(prefix, (34, 16, 16), strict=True)
    ):
        raise ValueError("Expected a 4 by 2048 readout")
    items = []
    for j in range(blocks):
        start = 2 * blocks + 32 * j
        base = prefix[0][2 * j : 2 * j + 2] + prefix[0][start : start + 32]
        items.append((base, *(p[16 * j : 16 * j + 16] for p in prefix[1:])))
    return items


def publisher(words):
    packets = codec.encode(words)
    tails = [codec.encode(w)[3] for w in words.reshape(-1, 64)]
    # Exact same bits as the single-chunk tail, regrouped by block.
    if (
        b"".join(t[k : k + 8] for k in (0, 8, 16) for t in tails) + b"".join(t[24:] for t in tails)
        != packets[3]
    ):
        raise ValueError("Packing error")

    def serve(request):
        if len(request) != 8 or len(set(request)) != 8 or max(request) >= len(tails):
            raise ValueError("Invalid block request")
        return b"".join(tails[j] for j in request)

    return packets[:3], serve


def select(method, low, high, choices, remaining, cost):
    if isinstance(method, bytes):
        if len(method) != 128 or set(method) != set(range(128)):
            raise ValueError("Invalid public order")
        return bytes(j for j in method if j in remaining)[:8]
    if method == "ordered":
        return bytes(sorted(remaining)[:8])
    if method != "adaptive":
        raise ValueError("Unknown order")
    # A certificate is already stable. Only include still-possible classes on
    # unresolved inputs. These upper and lower bounds use received data only.
    unresolved = np.array([v is None for v in choices])
    relevant = (high.sum(2) >= low.sum(2).max(1, keepdims=True)) & unresolved[:, None]
    shrink = ((high - low) * relevant[:, :, None]).sum(0).ravel()

    def rank(j):
        return -Fraction(int(shrink[j]), cost[j] + 1), j

    return bytes(sorted(remaining, key=rank)[:8])


def client(features, prefix, request, method):
    parts = split(prefix)
    prices = [codec.tail_size(p) for p in parts]
    low, high = certify.block_margins(features, prefix)
    vectors = certify.integers(features).reshape(len(features), 32, 64)
    remaining = set(range(len(parts)))
    down = sum(map(len, prefix))
    up = 0
    previous = [None] * len(features)
    certified_at = [None] * len(features)
    trace = []
    received = []
    initial = down
    while True:
        known = certify.decisions(low.sum(2), high.sum(2))
        if any(k is not None and k != v for k, v in zip(previous, known, strict=True)):
            raise ValueError("Previously certified decision changed")
        for i, k in enumerate(known):
            if k is not None and certified_at[i] is None:
                certified_at[i] = len(trace)
        total = sum(x is not None for x in known)
        trace.append(dict(blocks=received, certified=total, down=down, up=up, combined=down + up))
        if total == len(known) or not remaining:
            break
        ask = select(method, low, high, known, remaining, prices)
        if len(ask) != 8 or len(set(ask)) != 8 or not set(ask) <= remaining:
            raise ValueError("Duplicate or invalid selection")
        reply = request(ask)
        if len(reply) != sum(prices[j] for j in ask):
            raise ValueError("Partial block reply")
        offset = 0
        for j in ask:
            i, b = divmod(j, 32)
            length = prices[j]
            words = codec.decode((*parts[j], reply[offset : offset + length]))
            contribution = vectors[:, b] @ certify.integers(words)
            if np.any(contribution < low[:, i, b]) or np.any(contribution > high[:, i, b]):
                raise ValueError("Exact block contribution is outside its earlier bounds")
            low[:, i, b] = contribution
            high[:, i, b] = contribution
            offset += length
        up += len(ask)
        down += len(reply)
        received = list(ask)
        previous = known
        remaining.difference_update(received)
    return dict(initial=initial, trace=trace, decisions=known, certified_at=certified_at)


def study():
    features, weights, _ = certify.inputs()
    prefix, sender = publisher(weights)
    results = {rule: client(features, prefix, sender, rule) for rule in ("ordered", "adaptive")}
    truth = (certify.integers(features) @ certify.integers(weights).T).argmax(1).tolist()
    for result in results.values():
        if any(c is not None and c != t for c, t in zip(result["decisions"], truth, strict=True)):
            raise ValueError("Certificate disagrees with full precision")
        for percent in (50, 75, 90, 95, 100):
            found = next(
                (
                    i
                    for i, r in enumerate(result["trace"])
                    if 100 * r["certified"] >= percent * len(truth)
                ),
                None,
            )
            result.setdefault("first_round", {})[str(percent)] = found
    return dict(
        prefix_sha256=sha(b"".join(prefix)),
        total=len(truth),
        source_bytes=weights.nbytes,
        stream_bytes=sum(map(len, codec.encode(weights))),
        results=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    data = study()
    for name, result in data["results"].items():
        for p, n in result["first_round"].items():
            print(name, p, "percent", n, result["trace"][n] if n is not None else "not reached")
    if args.out:
        with args.out.open("x") as dest:
            json.dump(data, dest, indent=2)
            dest.write("\n")
