"""Post-hoc diagnostics for the fixed free-text evaluation.

Bootstrap whole held-out intents, keeping four phrasings and all response
positions together. No model selection uses these exploratory comparisons.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate import npz, savejson
from fit import ROOT

SEED, DRAWS = 67143, 20000


def paired_interval(total, den, draw):
    """Ratio of sums over sampled groups, with original and percentile limits."""
    if total.shape != den.shape or total.ndim != 1 or (den <= 0).any():
        raise ValueError("positive equal-size cluster vectors expected")
    values = total[draw].sum(1) / den[draw].sum(1)
    q = np.quantile(values, [0.025, 0.975])
    return dict(estimate=total.sum() / den.sum(), lower=q[0], upper=q[1])


def assemble(data, results):
    def lines(name):
        return list(map(json.loads, (data / (name + ".jsonl")).read_bytes().splitlines()))

    rows = lines("messages")
    subjects = {r["rid"]: r["subject"].encode("utf8") for r in lines("subjects")}
    train = [subjects[r["rid"]] for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    records = json.loads((results / "subject-rollouts.json").read_text())
    archive = npz(results / "subject-predictions.npz")
    responses = [subjects[r["rid"]] for r in test]
    if records["rid"] != [r["rid"] for r in test]:
        raise ValueError("response order")
    labels = [r["intent"] for r in test]
    groups, index = np.unique(labels, return_inverse=True)
    if len(groups) != 48 or not (np.bincount(index) == 4).all():
        raise ValueError("need 48 groups of four")
    lengths = archive["lengths"]
    if np.any(lengths <= 0):
        raise ValueError("empty subjects need an explicit convention")
    truth = archive["target"]
    if b"".join(t[:32] for t in responses) != truth.tobytes():
        raise ValueError("test answer alignment")
    pos = np.repeat(index, lengths)
    size = np.bincount(pos)
    first = np.cumsum(lengths) - lengths
    assert len(size) == len(groups) and size.sum() == len(truth)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(size), size=(DRAWS, len(size)))

    def interval(array):
        return paired_interval(np.bincount(pos, weights=array), size, draws)

    sections = {}
    local = archive["receiver_pred"]
    loss = archive["receiver_bits"]
    for k in ("wrong_request", "ngram", "changed", "decoded"):
        if k + "_pred" not in archive:
            continue
        other = archive[k + "_pred"]
        bit_compare = archive[k + "_bits"]
        sections[k] = dict(
            bits_per_byte=interval(loss - bit_compare),
            accuracy=interval((local == truth).astype(float) - (other == truth)),
            other_matches=interval(local == other),
            other_first_byte_hits=int((other[first] == truth[first]).sum()),
        )
    prefix = {k: [bytes.fromhex(s) for s in v] for k, v in records["prefix_hex"].items()}
    original = prefix["service"]
    history = [s[:12] for s in train]
    mode, freq = Counter(history).most_common(1)[0]
    seen = set(history)
    full_seen = set(train)
    matched = np.asarray([s in seen for s in original])
    overlap = {}
    for k, values in prefix.items():
        same = np.asarray([a == b for a, b in zip(values, original, strict=True)])
        overlap[k] = dict(seen=int(same[matched].sum()), unseen=int(same[~matched].sum()))
    audit = dict(
        description="Post-hoc sensitivity. Paired differences are receiver minus comparator.",
        seed=SEED,
        cluster_draws=DRAWS,
        clusters=len(groups),
        n_prompts=len(responses),
        n_bytes=len(truth),
        metric="Per-byte ratio of sums, paired 2.5th and 97.5th cluster-bootstrap percentiles.",
        training_prefix_occurrences=freq,
        training_mode=mode.hex(),
        modal_prefix_test_hits=original.count(mode),
        test_prefix_seen_in_training=int(matched.sum()),
        test_full_line_seen_in_training=sum(v in full_seen for v in responses),
        test_distinct_prefixes=len(set(original)),
        prefix_hits=overlap,
        first_byte_hits=int((local[first] == truth[first]).sum()),
        fixed_context=sections,
        caution="The 48 synthetic intent groups need not be exchangeable with future requests. These are sensitivity intervals. No interval is estimated from all-zero rollout indicators.",
    )
    return audit


def run(data=ROOT / "data", results=ROOT / "results"):
    out = assemble(data, results)
    savejson(results / "subject-audit.json", out)
    print("Repeated prefixes", out["test_prefix_seen_in_training"], "of", out["n_prompts"])
    print("Repeated full responses", out["test_full_line_seen_in_training"])
    print("Training-mode exact prefix matches", out["modal_prefix_test_hits"])
    for key, block in out["fixed_context"].items():
        print(key, "difference in bits per byte", block["bits_per_byte"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    config = parser.parse_args()
    run(config.data, config.results)
