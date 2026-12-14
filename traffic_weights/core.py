"""Streaming ridge classifier. No network, parsing of packets or dynamic code.

Each event is the output of an approved request/reply join. The caller supplies
the features for ONE fixed, versioned feature space. The bytes authenticated
here are inference weights plus schema, not a resumable training state.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"traffic-weights/readout-v1\0"
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
MAX_D = 4096
MAX_K = 256
MAX_FRAME = 512 * 1024
MAX_HEADER = 64 * 1024
ALGO = "unit-l2/centered-label/ridge/no-bias/fp32-v1"


def identifier(s):
    if type(s) is not str or not TOKEN.fullmatch(s):
        raise ValueError(
            "Use short opaque identifiers containing letters, digits, dot, hyphen or underscore"
        )
    return s


def check_digest(value):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a full lowercase SHA-256 digest")
    return value


def _unique(pairs):
    row = {}
    for k, v in pairs:
        if k in row:
            raise ValueError("Repeated JSON key")
        row[k] = v
    return row


def _invalid_constant(value):
    raise ValueError("Nonfinite JSON number")


def parse(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_FRAME:
        raise ValueError("Missing or oversized JSON record")
    try:
        d = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_constant
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("Malformed JSON record") from exc
    if type(d) is not dict:
        raise ValueError("Expected a JSON object")
    return d


def require(record, keys):
    if type(record) is not dict or set(record) != set(keys):
        raise ValueError("Required fields are " + ", ".join(sorted(keys)))


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def one_json(path, limit=MAX_HEADER):
    with Path(path).open("rb") as f:
        b = f.read(limit + 1)
    if len(b) > limit:
        raise ValueError("Input metadata too large")
    return parse(b)


def read_stream(stream):
    """Read one bounded JSON object at a time from an open binary stream."""
    i = 0
    while data := stream.readline(MAX_FRAME + 1):
        i += 1
        try:
            yield parse(data)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON on line {i}") from exc


def records(path):
    """Read bounded JSON lines from a local file."""
    with Path(path).open("rb") as f:
        yield from read_stream(f)


@dataclass(frozen=True, slots=True)
class Schema:
    feature_space: str
    dimension: int
    labels: tuple[str, ...]
    ridge: float = 0.1

    def __post_init__(self):
        identifier(self.feature_space)
        if type(self.dimension) is not int or not 1 <= self.dimension <= MAX_D:
            raise ValueError(f"Dimension must be between 1 and {MAX_D}")
        if type(self.labels) not in (list, tuple) or not 2 <= len(self.labels) <= MAX_K:
            raise ValueError(f"Use 2 to {MAX_K} distinct label names")
        object.__setattr__(self, "labels", tuple(identifier(s) for s in self.labels))
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Duplicate label")
        if type(self.ridge) not in (int, float) or not 1e-12 <= self.ridge <= 1e12:
            raise ValueError("Use a finite positive ridge coefficient from 1e-12 to 1e12")
        object.__setattr__(self, "ridge", float(self.ridge))

    @classmethod
    def from_dict(cls, d):
        require(d, ["dimension", "labels", "ridge", "feature_space"])
        return cls(**d)

    def to_dict(self):
        return dict(
            feature_space=self.feature_space,
            dimension=self.dimension,
            labels=list(self.labels),
            ridge=self.ridge,
        )

    def vector(self, values):
        if type(values) not in (list, tuple) or len(values) != self.dimension:
            raise ValueError("Feature dimension does not match schema")
        if any(type(v) not in (float, int) for v in values):
            raise ValueError("All features must be real numbers")
        try:
            x = np.asarray(values, dtype=np.float64)
        except OverflowError as exc:
            raise ValueError("Feature out of range") from exc
        # Preserve the input magnitude only long enough to normalize.
        with np.errstate(over="ignore", under="ignore"):
            norm = float(np.sqrt(np.sum(x * x)))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Expected a finite nonzero feature norm")
        return x / norm


def paired_event(request, response):
    """Join one approved feature record with a finished response by opaque ID."""
    require(request, ["id", "features"])
    require(response, ["id", "answer"])
    rid = identifier(request["id"])
    if rid != identifier(response["id"]):
        raise ValueError("Mismatched response ID")
    return dict(id=rid, features=request["features"], answer=identifier(response["answer"]))


@dataclass(frozen=True, slots=True, eq=False)
class Readout:
    schema: Schema
    weights: np.ndarray

    def __post_init__(self):
        w = np.asarray(self.weights, dtype="<f4", order="C")
        if w.shape != (len(self.schema.labels), self.schema.dimension) or not np.isfinite(w).all():
            raise ValueError("Expected a finite row for each label")
        # Immutable copy, independent of the observer's live training state.
        object.__setattr__(
            self, "weights", np.frombuffer(w.tobytes(), dtype="<f4").reshape(w.shape)
        )

    def encode(self):
        header = canonical(dict(spec=ALGO, schema=self.schema.to_dict()))
        return MAGIC + struct.pack("<I", len(header)) + header + self.weights.tobytes(order="C")

    @property
    def sha256(self):
        return hashlib.sha256(self.encode()).hexdigest()

    def predict(self, features):
        scores = self.weights.astype(np.float64) @ self.schema.vector(features)
        best = int(scores.argmax())
        return dict(label=self.schema.labels[best], scores=scores.tolist())


def load_model(path, expected=None):
    """Read a bounded, non-executable file, optionally under a trusted digest."""
    if expected is not None:
        check_digest(expected)
    max_size = len(MAGIC) + 4 + MAX_HEADER + MAX_K * MAX_D * 4
    with Path(path).open("rb") as f:
        raw = f.read(max_size + 1)
    if len(raw) > max_size:
        raise ValueError("Model file too large")
    if expected and not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected):
        raise ValueError("Model digest mismatch")
    if not raw.startswith(MAGIC) or len(raw) < len(MAGIC) + 4:
        raise ValueError("Wrong model version")
    n = struct.unpack_from("<I", raw, len(MAGIC))[0]
    if not 1 <= n <= MAX_HEADER:
        raise ValueError("Invalid metadata length")
    off = len(MAGIC) + 4
    meta = parse(raw[off : off + n])
    require(meta, ["spec", "schema"])
    if meta["spec"] != ALGO:
        raise ValueError("Unsupported numerical convention")
    spec = Schema.from_dict(meta["schema"])
    size = (len(spec.labels), spec.dimension)
    if len(raw) != off + n + 4 * math.prod(size):
        raise ValueError("Truncated or extended readout")
    w = np.frombuffer(raw, dtype="<f4", offset=off + n).reshape(size)
    result = Readout(spec, w)
    if result.encode() != raw:
        raise ValueError("Noncanonical model encoding")
    return result


class Receiver:
    """Ordered updates from approved features and hard class labels.

    This implementation tracks exact IDs in memory to reject duplicates.
    With the optional Inductor backend, only a fixed tensor step is compiled.
    """

    def __init__(self, schema: Schema, backend="numpy", ir_path=None):
        if backend not in {"numpy", "inductor"}:
            raise ValueError("Unknown backend")
        self.schema = schema
        self.backend = backend
        self._seen = set()
        self._p = np.eye(schema.dimension) / schema.ridge
        self._w = np.zeros((len(schema.labels), schema.dimension), dtype=np.float64)
        self._targets = np.eye(len(schema.labels)) - 1 / len(schema.labels)
        if backend == "inductor":
            from .inductor import build

            self._update = build(self._p, self._w, ir_path)
        else:
            self._update = update_numpy

    @property
    def count(self):
        return len(self._seen)

    @property
    def state(self):
        return Readout(self.schema, self._w)

    def admit(self, record):
        require(record, ["id", "answer", "features"])
        rid = identifier(record["id"])
        if rid in self._seen:
            raise ValueError("Duplicate event ID")
        name = identifier(record["answer"])
        if name not in self.schema.labels:
            raise ValueError("Unknown answer label")
        x = self.schema.vector(record["features"])
        k = self.schema.labels.index(name)
        new_p, new_w = self._update(self._p, self._w, x, self._targets[k])
        if not np.isfinite(new_p).all() or not np.isfinite(new_w).all():
            raise ArithmeticError("Update is not finite")
        v = Readout(self.schema, new_w)
        self._p, self._w = new_p, new_w
        self._seen.add(rid)
        return v


def update_numpy(p, w, x, y):
    q = p @ x
    gain = q / (1 + x @ q)
    return p - np.outer(gain, q), w + np.outer(y - w @ x, gain)
