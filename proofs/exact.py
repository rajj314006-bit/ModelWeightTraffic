"""Check the small constructive example using only Python's standard library.

All updates, normal equations, rank and margin calculations are rational.
Floating point is used only to serialize the expected FP32 fixture record.
No package or research-pipeline functions are imported.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "three-events"
EXPECTED = "4603780726b4728c6c2e8952794f97bf9da10dd3f7311f7341ed12ccbc912c58"


def check(test, statement):
    if not test:
        raise AssertionError(statement)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def act(a, x):
    return [[dot(row, v) for v in x] for row in a]


def multiply(a, b):
    return act(a, list(zip(*b, strict=True)))


def eye(n, factor=F(1)):
    return [[F(i == j) * factor for j in range(n)] for i in range(n)]


def outer_add(a, u, v):
    return [[x + g * h for x, h in zip(row, v, strict=True)] for row, g in zip(a, u, strict=True)]


def walk(examples, d, k, lam):
    """Check both inverse and normal equations at *each* prefix over Q."""
    history = []
    gram, p = eye(d, lam), eye(d, 1 / lam)
    w = b = [[F(0)] * d for _ in range(k)]
    history.append(w)
    for x, y in examples:
        check(dot(x, x) == 1, "unit feature")
        q = [dot(r, x) for r in p]
        den = 1 + dot(x, q)
        check(den > 0, "positive denominator")
        gain = [q_i / den for q_i in q]
        residual = [t - dot(row, x) for row, t in zip(w, y, strict=True)]
        p = outer_add(p, [-v for v in gain], q)
        w = outer_add(w, residual, gain)
        # Independent sufficient statistics. Never invert in the check.
        gram = outer_add(gram, x, x)
        b = outer_add(b, y, x)
        check(multiply(p, gram) == eye(d), "inverse invariant")
        check(multiply(w, gram) == b, "normal-equation invariant")
        history.append(w)
    return history


def canonical(schema, w):
    body = {"spec": "unit-l2/centered-label/ridge/no-bias/fp32-v1", "schema": schema}
    h = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii")
    return (
        b"traffic-weights/readout-v1\0"
        + struct.pack("<I", len(h))
        + h
        + b"".join(struct.pack("<f", float(c)) for row in w for c in row)
    )


def small():
    schema = json.loads((EXAMPLE / "schema.json").read_text())
    e = [json.loads(s) for s in (EXAMPLE / "events.jsonl").read_text().splitlines()]
    target = json.loads((EXAMPLE / "target.json").read_text())
    probes = json.loads((EXAMPLE / "probes.jsonl").read_text())
    labels = schema["labels"]
    check(len(set(x["id"] for x in [*e, probes])) == 4, "paired IDs")
    data = [
        (
            list(map(F, item["features"])),
            [F(name == item["answer"]) - F(1, 2) for name in labels],
        )
        for item in e
    ]
    hist = walk(data, 2, 2, F(schema["ridge"]))
    a, b = F(1, 4), F(1, 3)
    check(hist[2] == [[a, -a], [-a, a]] == target["matrix"], "event 2 weights")
    check(hist[3] == [[b, -a], [-b, a]], "event 3 weights")
    encoded = [canonical(schema, w) for w in hist]
    check([i for i, v in enumerate(encoded) if v == encoded[2]] == [2], "one bytewise hit")
    checksum = hashlib.sha256(encoded[2]).hexdigest()
    check(checksum == target["sha256"] == EXPECTED, "target digest")
    x = list(map(F, probes["features"]))
    scores = [[dot(r, x) for r in w] for w in hist[2:]]
    check(dot(x, x) == 41 and scores == [[-a, a], [F(1, 12), F(-1, 12)]], "scores")
    decisions = [labels[s.index(max(s))] for s in scores]
    check(decisions == ["dispatch", "assist"], "decision changes")
    print("PASS  event 2 only, then dispatch -> assist")
    print("      SHA-256", checksum)
    print("      scores x sqrt(41)", [[str(c) for c in s] for s in scores])

    # Uniform independent labels on the same three approved feature vectors.
    # Count actual state equalities, independently of the fingerprint check.
    hits = []
    for sequence in product(labels, repeat=3):
        stream = [
            (x_i, [F(name == label) - F(1, 2) for name in labels])
            for (x_i, _), label in zip(data, sequence, strict=True)
        ]
        states = walk(stream, 2, 2, F(schema["ridge"]))
        steps = [t for t, w in enumerate(states) if canonical(schema, w) == encoded[2]]
        check(steps == ([2] if sequence[:2] == tuple(labels) else []), "uniform-label hits")
        if steps:
            hits.append(sequence)
    check(F(len(hits), 2**3) == F(1, 4), "probability of a match")
    print("PASS  exact hit in 2 of 8 equally likely label sequences (1/4)")


def nonidentifiability():
    a = [[F(1), F(0)], [F(0), F(0)]]
    shifted = outer_add(a, [F(1), F(1)], [F(2), F(-3)])
    u = [[F(1), F(-1)], [F(0), F(1)]]
    v = [[F(1), F(1)], [F(0), F(-1)]]
    seen, new = [F(1), F(0)], [F(0), F(1)]
    check(u != v and act(u, [seen]) == act(v, [seen]), "identical observed logits")
    check(act(u, [new]) == [[-1], [1]] and act(v, [new]) == [[1], [-1]], "unseen")
    for x in product(map(F, range(-3, 4)), repeat=2):
        check(
            dot(a[0], x) - dot(a[1], x) == dot(shifted[0], x) - dot(shifted[1], x),
            "common shift",
        )
    print("PASS  unseen-direction ambiguity and common-score shift")


def finite_checks():
    # Multiple exact rational problems exercise non-axis-aligned directions.
    xs = ([F(1), F(0)], [F(0), F(1)], [F(3, 5), F(4, 5)], [F(-4, 5), F(3, 5)])
    n = 0
    for label_ids in product(range(3), repeat=4):
        ys = [[F(j == c) - F(1, 3) for j in range(3)] for c in label_ids]
        for lam in (F(1, 10), F(1), F(11, 7)):
            walk(zip(xs, ys, strict=True), 2, 3, lam)
            n += len(xs)
    print(f"PASS  {n} exact inverse and normal-equation prefix checks")

    tested = 0
    for scores in product(range(-2, 3), repeat=3):
        i = scores.index(max(scores))
        gap = scores[i] - max(s for j, s in enumerate(scores) if i != j)
        for errors in product(range(-1, 2), repeat=3):
            if gap <= 2 * max(map(abs, errors)):
                continue
            new = [s + d for s, d in zip(scores, errors, strict=True)]
            check(new.index(max(new)) == i, "margin certificate")
            tested += 1
    check(tested > 0, "nonvacuous bound")
    print(f"PASS  {tested} certified finite-grid winners")

    maps = list(permutations(range(4)))
    for p in maps:
        for k in range(5):
            count = sum(q[:k] == p[:k] for q in maps)
            check(count == math.factorial(4 - k), "candidate count")
    check(all((i + 1) % 4 != i for i in range(4)), "rotation has no fixed point")
    print("PASS  all 24 code maps, 120 compatible-set sizes and a fixed-point-free rotation")


if __name__ == "__main__":
    small()
    nonidentifiability()
    finite_checks()
