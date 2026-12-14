"""A lightweight, fixed feature map for authorized text and class replies.

This is a lossy signed hashing transform. It provides no privacy guarantee.
The same feature space, seed-free format and class order apply at inference.
"""

from __future__ import annotations

import hashlib
import re

from .core import MAX_D, Schema, identifier, require

TEXT_SPACE = "ascii-fold-word-byte345-blake2b-v1"
WORD = re.compile(rb"[a-z0-9\x80-\xff]+")
LIMIT = 4096


def text_features(text, dimension=1024):
    """Project surface word and within-word byte n-grams onto fixed bins."""
    if type(dimension) is not int or not 1 <= dimension <= MAX_D:
        raise ValueError("Invalid feature dimension")
    if type(text) is not str or len(text) > LIMIT:
        raise ValueError("Expected a bounded text string")
    raw = text.encode("utf8")
    if not 1 <= len(raw) <= LIMIT:
        raise ValueError("Expected 1 to 4,096 UTF-8 bytes")
    bins = [0] * dimension

    def add(key, weight):
        code = hashlib.blake2b(key, digest_size=8, person=b"traffic-text-v1").digest()
        bucket = int.from_bytes(code[:7], "little") % dimension
        bins[bucket] += -weight if code[-1] & 1 else weight

    for word in WORD.findall(raw.lower()):
        add(b"w" + word, 2)
        padded = b" " + word + b" "
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                add(b"g" + padded[i : i + n], 1)
    if not any(bins):
        raise ValueError("No usable text features")
    return bins


def text_schema(labels, dimension=1024, ridge=0.1):
    return Schema(TEXT_SPACE, dimension, labels, ridge)


def text_record(schema, record, *, probe=False):
    """Convert an explicit text record to the package's numerical schema."""
    if schema.feature_space != TEXT_SPACE:
        raise ValueError("Text input requires feature_space " + TEXT_SPACE)
    require(record, ["id", "text"] if probe else ["id", "text", "answer"])
    features = text_features(record["text"], schema.dimension)
    output = {"id": identifier(record["id"]), "features": features}
    if not probe:
        output["answer"] = identifier(record["answer"])
    return output
