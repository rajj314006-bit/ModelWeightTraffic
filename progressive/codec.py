"""A reversible precision ladder for finite BF16 matrices, using NumPy only.

All functions operate on little-endian uint16 bit patterns, never on FP16.
One packet set covers a positive multiple of 64 entries. Concatenate packets
by *stage* over the entire model. The receiver can consume a strict prefix.
See WIRE.md for the complete layout, rounding rules and limitations.
"""

from __future__ import annotations

import numpy as np

BLOCK = 64
BUDGETS = (4, 6, 8, 16)
MAX_FINITE = 0x7F7F
U16 = np.dtype("<u2")
U32 = np.dtype("<u4")


def finite(words):
    if words.dtype != U16 or not words.size or (words & 0x7FFF).max() > MAX_FINITE:
        raise ValueError("Expected nonempty finite BF16 words")


def float32(words):
    return (words.astype(U32) << 16).view("<f4")


def words32(x):
    """Round float32 to BF16, ties to even. Reject overflow."""
    u = np.asarray(x, dtype="<f4").view(U32)
    if (u & 0x7FFFFFFF).max() >= 0x7F7F8000:
        raise ValueError("Nonfinite or overflowing value")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(U16)


def pack(field, bits):
    """First entry goes in the low bits of the first byte."""
    a = field.ravel().astype(np.uint8, copy=False)
    width = 8 // bits
    out = a[::width].copy()
    for i in range(1, width):
        out |= a[i::width] << (i * bits)
    return out.tobytes()


def unpack(payload, bits):
    a = np.frombuffer(payload, dtype=np.uint8)
    width = 8 // bits
    out = np.empty((len(a), width), dtype=np.uint8)
    for i in range(width):
        out[:, i] = (a >> (i * bits)) & ((1 << bits) - 1)
    return out.reshape(-1, BLOCK)


def base(c):
    """First possible raw-magnitude distance of bucket c. c=127 is escape."""
    k = c.astype(np.int32)
    return np.where(k < 64, 4 * k, 256 + 8 * (k - 64))


def encode(words):
    """Return four byte strings. No floating point arithmetic in the codec."""
    finite(words)
    if words.size % BLOCK:
        raise ValueError("Matrix size must be divisible by 64")
    u = words.reshape(-1, BLOCK)
    mag = u & 0x7FFF
    maximum = mag.max(axis=1, keepdims=True)
    delta = (maximum - mag).astype(np.int32)
    c = np.where(delta < 256, delta // 4, np.minimum(127, 64 + (delta - 256) // 8))
    code = ((u >> 8) & 128).astype(np.uint8) | c.astype(np.uint8)
    escapes = c == 127
    residual = np.where(escapes, 0, delta - base(c)).astype(np.uint8)
    return (
        maximum.astype(U16, copy=False).tobytes() + pack(code >> 4, 4),
        pack((code >> 2) & 3, 2),
        pack(code & 3, 2),
        b"".join(pack((residual >> i) & 1, 1) for i in range(3))
        + mag[escapes].astype(U16, copy=False).tobytes(),
    )


def parts(packets):
    n = len(packets)
    if n not in (1, 2, 3, 4):
        raise ValueError("Invalid number of stages")
    head = packets[0]
    blocks, r = divmod(len(head), 34)
    if r or not blocks or any(len(p) != 16 * blocks for p in packets[1 : min(n, 3)]):
        raise ValueError("Invalid packet size")
    m = np.frombuffer(head, dtype=U16, count=blocks).reshape(-1, 1).astype(np.int32)
    if m.max() > MAX_FINITE:
        raise ValueError("Invalid block maximum")
    code = unpack(memoryview(head)[2 * blocks :], 4) << 4
    if n >= 2:
        code |= unpack(packets[1], 2) << 2
    if n >= 3:
        code |= unpack(packets[2], 2)
    c = code & 127
    lo = base(c)
    if np.any(lo > m) or np.any(c.min(axis=1) > 0):
        raise ValueError("Inconsistent bucket or maximum")
    return m, ((code & 128).astype(U16) << 8), c, lo


def tail_size(packets):
    if len(packets) != 3:
        raise ValueError("Need exactly three stages")
    c = parts(packets)[2]
    return 3 * c.size // 8 + 2 * int(np.count_nonzero(c == 127))


def decode(packets):
    """Accept only the prefix in hand. Return a flat array of BF16 words."""
    m, sign, c, lo = parts(packets)
    if len(packets) < 4:
        step = 1 << (8 - BUDGETS[len(packets) - 1])
        # Half-open midpoint. Use half the upper magnitude in the open tail.
        rep = np.where(c == 128 - step, lo + 128, (lo + base(c + step)) // 2)
        mag = np.maximum(0, m - rep)
    else:
        tail = memoryview(packets[3])
        width = c.size // 8
        escapes = c == 127
        count = int(np.count_nonzero(escapes))
        if len(tail) != 3 * width + 2 * count:
            raise ValueError("Invalid tail size")
        residual = unpack(tail[:width], 1)
        for j in (1, 2):
            residual |= unpack(tail[j * width : (j + 1) * width], 1) << j
        if np.any((c < 64) & (residual >= 4)) or np.any(residual[escapes]):
            raise ValueError("Invalid residual")
        mag = m - lo - residual
        raw = np.frombuffer(tail[3 * width :], dtype=U16)
        if np.any(raw > mag[escapes]):
            raise ValueError("Invalid escape")
        mag[escapes] = raw
        if mag.min() < 0 or np.any(mag.max(axis=1, keepdims=True) != m):
            raise ValueError("Inconsistent exact reconstruction")
    return (sign | mag.astype(U16)).ravel()


def bounds(packets):
    """Inclusive, per-coordinate bounds in numeric order, as signed BF16 words."""
    if len(packets) == 4:
        exact = decode(packets)
        return exact, exact
    m, sign, c, lo = parts(packets)
    step = 1 << (8 - BUDGETS[len(packets) - 1])
    hi = np.where(c == 128 - step, m, np.minimum(m, base(c + step) - 1))
    small, large = (m - hi).astype(U16), (m - lo).astype(U16)
    return (sign | np.where(sign, large, small)).ravel(), (
        sign | np.where(sign, small, large)
    ).ravel()


def baseline(words, kind, bits):
    """Virtual truncation or independent uniform quantization at a fixed rate."""
    finite(words)
    if kind == "high" and bits == 8:
        return words & 0xFF00
    if kind != "uniform" or bits not in (4, 6, 8):
        raise ValueError("Unknown baseline")
    values = float32(words).reshape(-1, BLOCK)
    maxlevel = (1 << (bits - 1)) - 1
    blockmax = np.abs(values).max(1, keepdims=True)
    # Normalize before dividing by the number of levels for tiny blocks.
    q = np.rint((values / np.where(blockmax == 0, 1, blockmax)) * maxlevel)
    return words32((q / maxlevel) * blockmax).ravel()
