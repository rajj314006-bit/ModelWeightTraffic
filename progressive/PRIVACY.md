# Can a public delivery order protect private inputs?

**Yes, in a restricted simulation.** We used the same exact internal
representations of 192 synthetic requests for every method. Only the final
four-choice projection was incomplete. An ordering computed from a separate
set of 128 public reference examples let every client receive the same byte
sequence. At a budget of 11,500 bytes it certified 179 of 192 decisions.
Using private inputs to choose which pieces to request certified 181.
Sending refinements in natural order certified 149.

The 11,500-byte example illustrates the tradeoff. It was selected after
observing the curves. The predeclared coverage levels and the complete
records are below. These results cover one known projection. They give
no guarantee for a partially delivered backbone.

## Why the order matters

Once an 8-bit approximation arrives, each group of 64 numbers still
contributes uncertainty to the possible final scores. A client might request
the pieces that matter most to its own prompts. The requested indices could
then tell the server something about those prompts.

A publisher can instead optimize an order offline against public examples,
then broadcast the ordered data as one file. Users can check answers locally
during an uninterrupted download. The server receives no query-dependent
index list. The simulation demonstrates this data flow. It makes no claim
of network anonymity, differential privacy or resistance to all side
channels. A user who cancels a download immediately after a local decision
can still reveal the stopping position.

## Four comparisons

All comparisons begin at 8,448 bytes with 112 provable answers. Each round
refines eight of the 128 blocks. A certificate requires a strict winner for
**every** compatible completion under the [integer bounds](WIRE.md).

| Method | How it selects blocks | Bytes charged |
| --- | --- | --- |
| Natural broadcast | Stored order | Downstream payload |
| Public broadcast | One sequence learned from 128 disjoint reference vectors | Payload plus a 128-byte order table for refinements |
| Ordered requests | Stored order requested in batches | Payload plus an index byte per requested block |
| Adaptive requests | Recomputed using the 192 test inputs, with no access to future bits | Payload plus an index byte per requested block |

The adaptive rule first drops already certified examples and classes that
can no longer win. For each remaining block, it adds the widths of that
block's contribution to eligible scores. It divides by the block's remaining
byte cost, including the request index. It selects eight blocks with the
highest ratios. All widths and costs come from data already received.
The public variant runs the same rule on the reference set and freezes the
permutation **before** replaying against the 192 test vectors.

## Results

Numbers are the earliest cumulative application bytes that reached or
exceeded each coverage threshold. Lower numbers mean earlier decisions.
Transport framing, signatures, proofs of inclusion, latency and the complete
hidden states are outside these counts.

| At least this share certified | Natural broadcast | Public broadcast | Ordered requests | Adaptive requests |
| --- | ---: | ---: | ---: | ---: |
| 50% | 8,448 | 8,448 | 8,448 | 8,448 |
| 75% | 10,974 | 9,602 | 11,054 | 9,524 |
| 90% | 12,246 | 11,426 | 12,366 | 10,582 |
| 95% | 12,488 | 11,888 | 12,616 | 11,628 |
| 100% | 12,488 | 12,616 | 12,616 | 12,616 |
| Mean first certificate, all inputs | 9,550 | 9,238 | 9,585 | 9,115 |
| Mean first certificate, 80 initially unresolved inputs | 11,093 | 10,344 | 11,177 | 10,049 |

The public order moves the 95% point forward by 600 bytes and increases the
total by 128 bytes. At 12,500 bytes, natural order has all 192 decisions and
public order still has 189. The adaptive protocol takes 12 request rounds
to reach 95%. On a real link, ordinary one-way delivery of the entire 12,488
bytes can easily be faster than even one extra network round trip. This is
evidence about **information order**. End-to-end timing remains an open question.

The complete integer comparison matched all 192 stored FP32 decisions.
The same full model, feature vectors and outputs appear in the original
experiment. No user-specific data went to a service. In a deployment,
authenticate the ordered release and all block commitments, verify the
base model and avoid logging private stopping behavior.

## Verify locally

```bash
python -m progressive.refine
python -m progressive.broadcast
python -m progressive.audit
```

[Follow-up design](EXTENSIONS.md) · [All requested blocks](evidence/refinement.json)
· [Public order and certification round for each example](evidence/broadcast.json)
· [Decision proof](certify.py) · [One-way receiver](broadcast.py)
· [Local download guide](../docs/DOWNLOADS.md)
