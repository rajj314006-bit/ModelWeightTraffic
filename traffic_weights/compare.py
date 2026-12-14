"""Compare aligned local readouts. Optional Theta arrays are descriptors only."""

from __future__ import annotations

import json
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from .core import identifier, require


def cosine(x, y):
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return None if norm == 0 else float(np.clip((a @ b) / norm, -1, 1))


def _descriptor(path, model):
    # Read only the bounded array layout produced by this package. These are
    # user-supplied descriptors, not authenticated attestations from Theta.
    from .theta import REVISION, tensor_name

    names = {"ordered.npy", "metadata.npy", "mean.npy"}
    try:
        with Path(path).open("rb") as fp:
            if fp.seek(0, 2) > 64 * 1024**2:
                raise ValueError("Descriptor too large")
            with zipfile.ZipFile(fp) as z:
                if (
                    set(z.namelist()) != names
                    or len(z.namelist()) != len(names)
                    or sum(i.file_size for i in z.infolist()) > 64 * 1024**2
                ):
                    raise ValueError("Unexpected descriptor archive")
                # NumPy validates the header and payload against the bytes in
                # memory. Avoid object arrays and pickle entirely.
                import io
                import math

                def array(name):
                    raw = z.read(name + ".npy")
                    buf = io.BytesIO(raw)
                    if np.lib.format.read_magic(buf) != (1, 0):
                        raise ValueError("Expected the NumPy v1 array format")
                    shape, _, dt = np.lib.format.read_array_header_1_0(buf)
                    if (
                        dt.hasobject
                        or dt.fields is not None
                        or dt.itemsize == 0
                        or len(shape) > 2
                        or buf.tell() + math.prod(shape) * dt.itemsize != len(raw)
                    ):
                        raise ValueError("Invalid array size")
                    buf.seek(0)
                    return np.load(buf, allow_pickle=False)

                ordered = array("ordered")
                metadata = array("metadata")
                mean = array("mean")
        if metadata.ndim or metadata.dtype.kind != "U" or metadata.nbytes > 512 * 1024:
            raise ValueError("Invalid descriptor metadata")
        meta = json.loads(metadata.item())
    except (zipfile.BadZipFile, EOFError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Cannot read descriptor") from exc
    if (
        type(meta) is not dict
        or meta.get("revision") != REVISION
        or meta.get("input_sha256") != model.sha256
        or meta.get("schema") != model.schema.to_dict()
        or meta.get("tensor") != tensor_name(model.schema)
        or meta.get("covered") != model.weights.size
        or meta.get("shape") != list(ordered.shape)
        or ordered.ndim != 2
        or ordered.shape[1] != 128
        or ordered.shape[0] < 1
        or ordered.dtype != np.dtype("<f4")
        or not np.isfinite(ordered).all()
        or mean.dtype != np.dtype("<f8")
        or not np.array_equal(ordered.astype(float).mean(0), mean)
    ):
        raise ValueError("Descriptor does not match this model or pipeline")
    return ordered.astype(float)


def compare(left, right, probes, left_theta=None, right_theta=None):
    """Report equality and a sufficient stability check for each score vector.

    A certificate here uses exact differences of the actual computed binary64
    scores. It makes no claim about rounding inside a different inference engine.
    """
    if left.schema != right.schema:
        raise ValueError("Use the same schema and class order in both models")
    if (left_theta is None) != (right_theta is None):
        raise ValueError("Supply both descriptors or neither")
    seen = set()
    rows = []
    for q in probes:
        require(q, ["id", "features"])
        rid = identifier(q["id"])
        if rid in seen:
            raise ValueError("Duplicate probe ID")
        seen.add(rid)
        a, b = (model.predict(q["features"]) for model in (left, right))
        # Convert each float to its exact rational value before subtracting.
        scores = list(map(Fraction, a["scores"]))
        first, second = sorted(scores, reverse=True)[:2]
        gap = first - second
        err = max(abs(s - Fraction(t)) for s, t in zip(scores, b["scores"], strict=True))
        rows.append(
            dict(
                id=rid,
                left=a["label"],
                right=b["label"],
                left_gap=float(gap),
                max_score_delta=float(err),
                margin_certified=gap > 2 * err,
            )
        )
    if not rows:
        raise ValueError("Provide at least one probe")
    result = dict(
        left_sha256=left.sha256,
        right_sha256=right.sha256,
        identical_record=left.encode() == right.encode(),
        weight_cosine=cosine(left.weights, right.weights),
        tested=len(rows),
        same_choice=sum(v["left"] == v["right"] for v in rows),
        margin_certified=sum(v["margin_certified"] for v in rows),
        probes=rows,
    )
    if left_theta is not None:
        x, y = _descriptor(left_theta, left), _descriptor(right_theta, right)
        if x.shape != y.shape:
            raise ValueError("Descriptor shapes differ")
        result["theta"] = dict(
            ordered_cosine=cosine(x, y),
            mean_cosine=cosine(x.mean(0), y.mean(0)),
            shape=list(x.shape),
        )
    return result
