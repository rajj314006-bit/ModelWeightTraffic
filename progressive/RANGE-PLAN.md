# Study D · Can an ordinary HTTP server deliver exact early decisions?

This is exploratory. We added this experiment after A and the first three
BF16 preview runs. We inspected the four final Pythia layouts and counted
the vocabulary rows used by the public probes before choosing 32 ranges.
No results from the selective receiver were observed during that choice.

**Hypothesis.** With a known GPT-NeoX implementation and fixed public probes,
a receiver can compute exact decisions without the whole file. The reason
is the computational dependency graph. Untied input embeddings are indexed
only by the supplied tokens. A restricted final projection needs only the
requested output rows. All transformer layers, normalization weights,
position rules, configuration and tokenizer must be present and correct.

1. Use the four unmodified Pythia step-143000 releases in [the pins](releases.json).
   Use the phase A token sequences for full-vocabulary teacher forcing.
   Separately use the original four-class system instruction as plain text,
   followed by a newline, `Ticket: `, the synthetic test text, a newline and
   `Answer:`. Prepend the start token. Compare just the four next tokens
   obtained by separately encoding a space and A, B, C or D.
2. Precompute and freeze a public schedule independent of any user's own
   queries. Include the union of all input rows for both tests. Merge input
   reads into at most 32 contiguous groups by leaving the largest internal
   gaps unrequested. Include the small contiguous interval spanning the four
   possible output IDs. Split individual HTTP reads at 32 MiB. Report both
   ideal scalar coverage and actual requested bytes.
3. Derive per-range SHA-256 values from a separate, complete, digest-verified
   read. The receiver must have the authentic schedule, configuration,
   tokenizer and implementation in advance. The reference copy supplies
   no weights or features to that receiver.
4. Request stage 1 via HTTP 206, verify the bytes, run all 192 restricted
   decisions and reject a probe needing an absent row. Only then fetch the
   rest of the output projection. Run the 2,744 next-token decisions with
   unobserved input rows still absent. Only after those results fetch the
   remaining bytes, check the whole hash and repeat both tests. Compare
   logits, decisions and the original phase A per-message measurements.
5. Keep all failures. Record HTTP calls, byte totals, processing and waiting
   time. Disclose the separate schedule preparation, range and client memory
   costs. There is no general speed claim. No unregistered private input
   should determine what the server sees.
