# Exploratory follow-ups

These analyses were added **after** observing the first prefix and
fixed-hidden-state results. They do not change the original protocol.
They address where additional bytes might be worth requesting.

## Selective refinement of a fixed projection

Freeze the known 192 BF16 hidden vectors and the four readout rows used by
the certificate experiment. Start from its exact same 8-bit prefix. Allow
the client to ask the cooperating publisher for the remaining bits of
eight 64-value blocks at a time. Use 128 block indices. Compare two orders.

1. Ask in row-major order.
2. Among requests without a certificate, consider only classes that can
   still win. Sum the exact interval width contributed by each remaining
   block over those examples. Rank by width per byte (including a one-byte
   request index). Break ties by increasing index. Select eight blocks
   using only the information already received.

The client sees no other tail data. Stop requesting blocks once every
decision has a strict certificate or all blocks are exhausted. Report bytes
and rounds needed for at least 50%, 75%, 90%, 95%, and 100% coverage. Count
request indices, residuals and escapes. Per-request transport and proof
overheads remain separate. This is an idealized protocol for a trusted
local sender. Many small round trips may cost more than the saved bytes.

## Continuous download replication

Keep the initial trial, then repeat the four declared combinations three
times in rotating order. Check the first eight probe strings from each
received model against the separate offline evaluations. Count a result
as early only if the worker returned before **both** the sender's final
write and the receiving loop's final stage timestamp. Report every trial.
Elapsed time varies under shared CPU load. Speeds refer to application
bytes, without TCP or TLS overhead.
