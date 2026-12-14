# Follow-up to D · A tied, sharded 3B model

We chose this test after seeing constant four-choice answers from the
first three unmodified Pythia releases in [study D](RANGE-PLAN.md).
The target here is a meaningful task on an instruction model with a
previously observed **nonconstant** answer distribution. Phase 1 and
the full BF16 reconstruction in B give the reference outcomes. This
follow-up is exploratory, with a known target.

Use the same 192 synthetic support requests, system instruction, tokenizer,
cache convention, padding, BF16 backbone, FP32 projection and four token
IDs as the complete SmolLM3-3B baseline in B. The user’s own queries play
no role in selection. Derive a single public list of 32 contiguous groups
covering the union of input, pad and candidate rows, using D's gap rule
with the actual vocabulary size.

Prepare a digest schedule on a separate verified copy of both original
shards. At the receiver, request the two headers, every byte of the
transformer backbone and only the scheduled rows of the shared vocabulary
matrix. Use the original, ordinary safetensors bytes and record whether
requests were live HTTPS 206 or a replay. Count every received model
byte. Buffers for unavailable rows must contain NaNs. Reject a missing
input row and a premature full projection. Run all 192 decisions and
retain the complete four-way score vector for each one.

Only after saving the first result in memory should the receiver ask for
the other vocabulary bytes. Check both full SHA-256 values and repeat the
192 decisions. Compare both sets with each other and with the independently
restored BF16 baseline. Report all discrepancies, byte fractions, elapsed
times, task-label accuracy and the distribution of answers.

Because the embedding is tied, all vocabulary rows are needed for the
usual unrestricted final projection. We expect modest savings in the
restricted case. The schedule can reduce required bytes, with no promise
of a wall-clock win, unrestricted generation or a model safety verdict.
