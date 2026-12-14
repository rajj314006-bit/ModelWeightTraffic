# A reversible BF16 weight stream

This is a research format for cooperative distribution. The server changes
the order of information so that a receiver sees a rough version of **all**
layers first. A publisher can host four static objects on a normal HTTPS
server. Only a compatible downloader can interpret these objects. An
ordinary file transfer continues to use its original order.

## Accounting and trust

`MWT-BF16-1` has a trusted, external [stage table](wire.py). It specifies
ordered source shard names, byte lengths, SHA-256 digests, and the four
ordered stage sizes and digests. The canonical encoding is compact,
key-sorted UTF-8 JSON. Labels are never opened as paths by the decoder.
Authenticate the table independently. Anyone who can replace the table
and the stream can produce self-consistent hashes.

A transfer consists of the four stage bodies in order. Byte counts include
every original safetensors header, vector, block maximum, sign, precision
bit and escape. They exclude transport framing, TLS, the external table
and preinstalled model configuration and tokenizer. The table digest is
recorded separately. The primary denominator is the sum of the original
safetensors file sizes. The second is the total of the four stage bodies.
Final-stage decoding includes all original headers and is checked against
each source digest.

This example has deliberately narrow limits. Each source shard contains
finite little-endian BF16 vectors or matrices only. Each matrix has a
multiple of 64 entries. The first 8 bytes give the header length, up to
1 MiB. Shards are limited to 8 GiB and positive axes no larger than 2²⁰.
No custom model code is loaded. Repeated names, overlapping ranges, holes,
unrecognized shapes, extra data and missing bytes are rejected.

## Scalar mapping

Read each BF16 pattern as an unsigned 16-bit integer `u`. Keep the sign
separate and let `a = u & 32767`. For nonnegative finite BF16, this raw
magnitude increases with numeric value. In each consecutive block of 64,
store the largest raw magnitude `m`. Let `d = m − a`. These are integer
distances between BF16 patterns. They are not real-valued differences.

| Distance | Magnitude bucket `c` | Residual |
| --- | --- | --- |
| 0 through 255 | `floor(d / 4)` | `d mod 4` |
| 256 through 759 | `64 + floor((d − 256) / 8)` | `d mod 8` |
| 760 or more | 127 | zero plus raw 16-bit magnitude |

The high bit of the 8-bit code is the sign. The low seven bits contain
`c`. A small entry far below a block maximum can require an escape. The
compressed stream can exceed the original size on extreme inputs.

## Packing order

For each stage visit shards in table order, then tensors by ascending data
offset. Split flat matrices into chunks of 2²⁰ entries or the aligned
remainder. Each chunk has `B` blocks of 64. Pack the first value into the
least significant available bits of each byte. Multi-byte integers are
little-endian.

| Stage | Per matrix chunk | Other data |
| --- | --- | --- |
| 4 | `2B` bytes of maxima followed by `32B` bytes of high nibbles | Copy each shard header at the start of its shard and every vector verbatim at its position |
| 6 | `16B` bytes of code bits 3 and 2 | None |
| 8 | `16B` bytes of code bits 1 and 0 | None |
| Exact | Three `8B`-byte bit planes of the residual, least significant first, then two bytes per escape in coordinate order | None |

For each 64 matrix values the three prefixes cost 34, 50 and 66 bytes.
The full chunk costs 90 bytes per block plus two bytes per escape.
The magnitude table is a design choice. It uses neither calibration data
nor gradients. The operation is CPU-only in this implementation.

## Preview and reconstruction

Define `L(c)` to be `4c` for `c < 64` and `256 + 8(c − 64)` otherwise.
At precision `p` replace missing bucket bits by zeros to obtain `c₀`. Let
`s = 2^(8 − p)`. For ordinary groups choose the midpoint of
`[L(c₀), L(c₀+s))`. In the open-ended group that contains the escape, choose
`L(c₀) + 128`. Subtract from `m`, clamp at zero, and reattach the sign.
These representatives are approximations. They need not attain the block
maximum.

Once the tail arrives, every non-escape has the original distance
`d = L(c) + residual`. Subtracting from `m` recovers exactly `a`. For an
escape just read the transmitted raw magnitude. Reattaching the retained
sign therefore recovers every scalar bit, including negative zero and
subnormals. The decoder rejects noncanonical residuals, impossible escapes
and inconsistent block maxima. A byte comparison or full hash still
matters for integrity.

The [tests](../tests/test_progressive.py) exhaust the finite scalar patterns
under two groupings and exercise malformed packets, vector placement,
checkpoints with different final bits, and whole-file verification.
[The model loader](runtime.py) constructs an uninitialized architecture
from the pinned config and fills every named parameter exactly once.
The receiver is given only the verified prefix streams for its stage.
The complete version is loaded through this same path.

## A bound on a much narrower problem

Assume a known, complete hidden vector `x`, a known class layout, and only
the final projection in transit. Consider one logit `x · w`. An observed
bucket bounds the missing distance between `L(c₀)` and
`min(m, L(c₀+s) − 1)`, inclusive. If the group contains the escape the upper
limit is `m`. Convert those distances back to signed weight endpoints. A
negative sign reverses the order.

Take the minimum and maximum of each endpoint product with its known
feature. Sum within each block. The true original must attain the stored
maximum somewhere in that block. Force one eligible coordinate to the
maximum magnitude and choose the smallest additional cost for a lower
bound, or smallest reduction for an upper bound. Omitting digest and
suffix-length constraints only enlarges this set of possible weights.

[The checker](certify.py) computes these bounds with Python integers.
Multiplying any finite BF16 number by 2¹³³ produces an exact integer. All
products therefore share a factor of 2²⁶⁶, which cancels in comparisons.
A strict win requires one lower logit bound to exceed **every** other
upper bound. Ties and overlaps yield abstention. This proves a claim about
the exact real-valued linear function on the stated inputs. It does not
bound floating-point implementation error or changes to hidden vectors.

## Why a universal prefix verdict is impossible

[Two valid files](certify.py) encode 2 × 64 linear classifiers. Every
weight is zero except the last, which is +1 in one and −1 in the other.
The last input coordinate is 1. Class 0 scores zero, and class 1 wins
only in the first file. The two 344-byte files share the first **343 bytes**
and differ by one sign bit in the last byte. Any rule seeing only those
343 bytes and no distinguishing side information must give the same answer
for both. It must abstain or sometimes be wrong. With equal priors it
cannot exceed 50% success on this pair. This existence proof places no
upper bound on average accuracy for a specified natural distribution.
