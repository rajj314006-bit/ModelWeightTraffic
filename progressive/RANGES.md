# Exact decisions from ordinary model files

An HTTPS client can decide **which bytes to ask for first**. A fixed
public test suite can need fewer bytes than a full model, even on a
server that knows nothing about inference. This requires correct byte
ranges, a known architecture and trusted reference information. A passive
network observer cannot perform the same calculation on TLS ciphertext.

[Study plan](RANGE-PLAN.md) · [Schedules](evidence/schedules/) ·
[Public token IDs](evidence/pythia-ids.json) · [Receipts](evidence/selective/) ·
[Independent load](evidence/direct/) · [Offline verifier](dependencies.py)

## What finished early

We used the original, unmodified safetensors files for the final checkpoints
of four Pythia models. Each transfer used ordinary HTTPS 206 responses.
The receiver ran each stage before it requested the next. Percentages use
the **entire original file**, including the header, as denominator.
The first column gives an idealized comparison using exactly 281 input and
4 output rows. The next two columns are measured, cumulative model bytes.

| Pythia | Ideal four-choice | Actual four-choice | Full-vocabulary test | Entire file |
| --- | ---: | ---: | ---: | ---: |
| 14M | 8.75% | 6,852,656 (24.35%) | 19,712,304 (70.04%) | 28,143,920 |
| 31M | 15.79% | 18,415,432 (30.19%) | 44,134,728 (72.35%) | 60,997,960 |
| 70M | 27.07% | 111,385,064 (39.54%) | 214,262,248 (76.06%) | 281,715,176 |
| 160M | 52.54% | 393,813,560 (60.65%) | 548,129,336 (84.42%) | 649,308,728 |

**Restricted test.** For each model the four FP32 scores per prompt
matched the final run bit for bit on all 192 synthetic support requests.
The maximum absolute difference was zero. Every model chose A on every prompt. Each had
**48 correct answers out of 192**, the same accuracy as a constant guess
on this balanced four-way task. These base models received a plain-text
instruction, without instruction tuning or demonstrations.
Matching a known model's decision is much easier to interpret when it
chooses more than one answer. This weakness led to a
[separate 3B test plan](TIED-PLAN.md).

**Full-vocabulary test.** Across 2,744 teacher-forced positions per model
the early and full top-token IDs agreed at all 10,976 positions. We supplied
the previous words from the public test texts and scored the next token
against the entire vocabulary. The 192 per-message losses and hit counts
per model also matched the earlier, separately collected
[complete-file records](evidence/panel.jsonl). These are repeated measures
on the same messages. They do not constitute 10,976 independent tests
of accuracy or evidence for free-form generation.

**Independent control.** We then loaded four fresh verified copies with
Transformers' standard `from_pretrained` path. We computed both the same
four-row projection and a separate projection over all 50,304 tokens
followed by selection of those four scores. The directly loaded four-row
scores had exactly the recorded SHA-256 on every model. The wider matrix
multiplication changed some last digits. Its largest absolute score
difference was 0.0006104 and all 768 four-way choices remained the same.

## Why the result is exact for these inputs

Write the input embedding as E, the complete transformer and final
normalization as F, and the output projection as W. The two vocabulary
matrices are separate in these releases. Given public token IDs x and
candidate IDs C, the tested score vector is

```text
hidden = F(E[x], positions, mask)
scores = W[C] × hidden
```

Consider any two valid completions that agree on all fetched parameters,
configuration, tokenizer and implementation. Lookup returns the same
vector at every input position. Induction over the transformer layers
gives identical hidden states, because all layer parameters and incoming
states agree. Every requested output row agrees, so the selected scores
and deterministic argmax agree. This is an exact dependency argument.
It assumes a fixed execution path, batch shape and numerical rules and no
side effect from unused weights. Floating-point kernels can differ if
the computation itself changes.

The teacher-forced test additionally fetches **every** output row for the
softmax. Its input is fixed in advance, so the unused input rows remain
irrelevant. In a free-running generation the next token may need a missing
embedding. A tied embedding would require the same rows for both input
and output. Neither case inherits the full-vocabulary byte savings here.

## How the byte schedule works

1. A separate preparation pass checks the full file against a pinned digest
   and derives SHA-256 for every disjoint interval. Establish trust in this
   schedule and the tokenizer, configuration and program independently of
   the server. A whole-file hash alone cannot authenticate a partial read.
2. The client requests the original header, all backbone weights, 32 groups
   of input rows and the compact interval spanning the four answer rows
   (IDs 329, 378, 330, 399). Received bytes must match their interval
   digests. Unreceived slots are filled with NaNs. Three controls attempt
   a missing input, a missing output and a premature full projection.
   All three must fail before the restricted test starts.
3. The client requests the remaining output rows, then scores the
   full-vocabulary test. Once it has that result it asks for the remaining
   input rows, checks the original SHA-256 and repeats both calculations.
   A modified unused byte could change the final identity without changing
   the earlier decision.
4. The same public ranges are used for everyone. The service sees the
   requested file, intervals, timing and whether a client stops. A full
   scheduled fetch avoids prompt-dependent selection. This does not hide
   the download or provide anonymity.

### Minimizing overfetch for a fixed number of ranges

For sorted distinct required rows, start with the interval from the first
to the last. Each additional interval can remove at most one internal gap.
Extending either endpoint beyond a required row never improves coverage.
Hence a minimum-length union of at most k intervals discards the k−1
largest positive gaps. Ties use the earlier gap. The [implementation](schedule.py)
also splits network reads above 32 MiB. This optimality argument applies
to vocabulary row count at a fixed group budget, without network latency
or per-request costs.

| Maximum input groups | 1 | 8 | 32 | 64 | 128 | 271 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input rows requested | 45,157 | 34,208 | 17,368 | 8,900 | 3,010 | 281 |

Real requests include the header, other matrices and the 71 output rows.
There is a large cost to reading contiguous areas. The schedule was chosen
after inspecting public token IDs. There was no optimization for a
particular link or a private user's input.

## Measured cost

The following times are **cumulative** from the start of range reading,
including stage computation. Request counts are **incremental** scheduled
reads per stage, excluding transport retries. The client used at most three
concurrent reads, with two CPU inference threads on a shared Linux host.

| Model | Scheduled requests | First result | Full vocabulary | Complete and repeated |
| --- | ---: | ---: | ---: | ---: |
| 14M | 35 + 2 + 32 | 10.94 s | 20.49 s | 32.24 s |
| 31M | 35 + 2 + 32 | 8.91 s | 21.19 s | 34.17 s |
| 70M | 37 + 5 + 32 | 25.97 s | 48.52 s | 90.51 s |
| 160M | 46 + 6 + 32 | 95.46 s | 140.89 s | 258.50 s |

The deliberate gaps between network stages prove which bytes were available
when each answer was obtained. They give no speed advantage over an ordinary
uninterrupted transfer. Elapsed times include neither the separate enrollment
pass nor preinstalled metadata. TLS framing, HTTP headers, redirects and
retries are outside the byte counts. The reference implementation allocates
space for the full file and a full FP32 model. These are transfer savings
for the early result, with no claim of lower peak memory. The final transfer
still consumes 100% of the source payload.

## Reproduce

Run from the repository root. The first command uses NumPy only, verifies
the stored measurements and recomputes coverage. It cannot establish what
an external server sent. The other three commands are optional, require
the [research environment](../REPRODUCE.md) and each read about 1.02 GB
of model files plus any missing metadata. Use new output directories.
The receiver can use the checked-in schedules without the preparation run.

```bash
python -m progressive.dependencies
python -m progressive.schedule --models runs/models --cache runs/prefixes --out runs/schedules --download
python -m progressive.selective --models runs/models --out runs/partial --download
python -m progressive.direct --models runs/models --out runs/direct --download
```

To test a new enrollment use `--schedules runs/schedules` on the receiver.
For offline inference omit `--download`, install the pinned metadata under
`runs/models/MODEL/` and place the corresponding weights under
`runs/models/MODEL/step143000/model.safetensors`. Offline schedule
preparation also needs the [saved 128-row prefixes](ranges.py).

A server can decline ranges. Some formats compress or encrypt the contents,
share parameters, shard differently or run arbitrary code. This receiver
handles the four explicitly supported public files with remote code disabled.
For unknown artifacts the general-purpose [local reader](../docs/DOWNLOADS.md)
can give a format hint or abstain. It never executes unknown models.
