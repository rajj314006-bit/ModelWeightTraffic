"""Numeric features of an actual safetensors file prefix. Pure NumPy.

A small, purposely narrow reader for the pinned Pythia, SmolLM2 and Qwen2.5
files. A prefix is an estimate input only. Never load code or trust a file
based on its prefix. The observer doesn't take a step number, name or path.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct

import numpy as np

BUDGETS = (16, 128, 2048)
# No metadata is part of this feature vector.
FEATURES = (
    "rms",
    "rms_scaled",
    "norm_cv",
    "norm_q10",
    "norm_q90",
    "norm_max",
    "kurtosis",
    "column_cv",
    "center_fraction",
    "cos_mean",
    "cos_rms_scaled",
    "cos_abs_q90_scaled",
    "cos_neighbor",
    "top_pc_mass",
    "centered_pc_mass",
    "positive_fraction",
)
FORMATS = {"F16": "<f2", "F32": "<f4", "BF16": "<u2"}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def unique(pairs):
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("Duplicate tensor or field")
    return parsed


def read_n(source, n):
    buf = bytearray()
    while len(buf) < n:
        part = source.read(n - len(buf))
        if not part or len(part) > n - len(buf):
            raise ValueError("Truncated or invalid prefix")
        buf.extend(part)
    return bytes(buf)


def layout(source):
    """Read the header once. Require a first matrix at payload offset zero."""
    count = read_n(source, 8)
    n = struct.unpack("<Q", count)[0]
    if not 2 <= n <= 1_048_576:
        raise ValueError("Unsupported header length")
    raw = read_n(source, n)
    table = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(table, dict):
        raise ValueError("Expected an object")
    found = []
    for key, info in table.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError("Invalid tensor record")
        offsets = info.get("data_offsets")
        if (
            type(offsets) is not list
            or len(offsets) != 2
            or not all(type(a) is int for a in offsets)
        ):
            raise ValueError("Bad offsets")
        if offsets[0] == 0:
            found.append((key, info))
    if len(found) != 1 or found[0][0] not in {"embed_out.weight", "model.embed_tokens.weight"}:
        raise ValueError("Unsupported first tensor. Abstain.")
    key, first = found[0]
    shape, kind = first.get("shape"), first.get("dtype")
    if not isinstance(shape, list) or len(shape) != 2 or not all(type(k) is int for k in shape):
        raise ValueError("Bad shape")
    if not isinstance(kind, str) or kind not in FORMATS:
        raise ValueError("Bad precision")
    rows, width = shape
    if not (2048 <= rows <= 200000 and 32 <= width <= 4096):
        raise ValueError("Outside study dimensions")
    stride = width * np.dtype(FORMATS[kind]).itemsize
    if first["data_offsets"] != [0, rows * stride]:
        raise ValueError("Inconsistent first matrix")
    return count + raw, key, kind, width, stride


def matrix(payload, kind, width):
    a = np.frombuffer(payload, dtype=FORMATS[kind])
    if kind == "BF16":
        a = (a.astype("<u4") << 16).view("<f4")
    return a.reshape(-1, width).astype(np.float64)


def statistics(x):
    """Aligned vocabulary rows. At most 256 indices enter the Gram matrix."""
    n, d = x.shape
    if n < 4 or not np.isfinite(x).all():
        raise ValueError("Missing or nonfinite input")
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-18:
        raise ValueError("Degenerate matrix")
    x = x / rms
    row_norm = np.sqrt(np.mean(x**2, axis=1))
    if row_norm.min() < 1e-12:
        raise ValueError("Zero embedding row")
    u = x / (row_norm[:, None] * np.sqrt(d))
    neighbor = (u[1:] * u[:-1]).sum(1).mean()
    g = u[np.linspace(0, n - 1, min(n, 256), dtype=int)]
    gram = g @ g.T
    off = gram[np.triu_indices(len(g), k=1)]
    centered = g - g.mean(0)
    cov = centered @ centered.T
    if np.trace(cov) <= 1e-12:
        raise ValueError("No variation among rows")
    v = [
        rms,
        rms * np.sqrt(d),
        row_norm.std() / row_norm.mean(),
        np.quantile(row_norm, 0.1),
        np.quantile(row_norm, 0.9),
        row_norm.max(),
        np.mean(x**4),
        np.sqrt(np.mean(x * x, axis=0)).std(),
        np.mean(x.mean(0) ** 2),
        off.mean(),
        np.sqrt(d * np.mean(off**2)),
        np.sqrt(d) * np.quantile(np.abs(off), 0.9),
        neighbor,
        np.linalg.eigvalsh(gram)[-1] / np.trace(gram),
        np.linalg.eigvalsh(cov)[-1] / np.trace(cov),
        (x > 0).mean(),
    ]
    if not np.isfinite(v).all():
        raise ValueError("Invalid features")
    return [float(k) for k in v]


def read_prefixes(source, budgets=BUDGETS):
    """Yield one result before the next read. No calls to seek, stat or tell."""
    header, key, kind, width, stride = layout(source)
    seen = 0
    payload = bytearray()
    for rows in budgets:
        if type(rows) is not int or not seen < rows <= BUDGETS[-1]:
            raise ValueError("Unsupported budget")
        payload.extend(read_n(source, (rows - seen) * stride))
        seen = rows
        yield {
            "rows": rows,
            "bytes": len(header) + len(payload),
            "prefix_sha256": sha(header + payload),
            "matrix": key,
            "dtype": kind,
            "width": width,
            "features": statistics(matrix(payload, kind, width)),
        }


def observe(payload, rows=128):
    return next(read_prefixes(io.BytesIO(payload), (rows,)))
