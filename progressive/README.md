# What the first part of a model download can tell us

A user can identify **candidates** early, estimate a limited property of
related releases, or run an approximate model if the publisher cooperates.
A fourth approach uses ordinary HTTP ranges for exact tests with a fixed
set of inputs. None is a general safety classifier.

[Offline interactive replay](../reports/download-lab.html) ·
[Site-independent local checker](../docs/DOWNLOADS.md) ·
[Design recorded before measurement](PLAN.md) ·
[Encoding and proofs](WIRE.md) · [Machine-readable evidence](evidence/)

## Three live checks with a site-independent reader

These were ordinary public HTTPS requests initiated by our test client.
Only application response bytes entered the reader. Candidate identification
used SHA-256 of a bounded prefix. Final identity used the length and full
SHA-256 of a pinned file.

| Public source | Bytes for candidate | Complete bytes | Final check |
| --- | ---: | ---: | --- |
| GitHub · lab checkpoint | 34,264 | 992,216 | Match |
| Hugging Face · Pythia 14M, step 143000 | 41,264 | 28,143,920 | Match |
| Hugging Face · SmolLM2 135M Instruct, GGUF Q4_K_M | 32,792 | 105,454,432 | Match |

[The receipts](evidence/downloads.json) record the callback positions
and final hashes. Changing one bit at the end left the candidate unchanged
and failed full verification. Missing, extra, unknown, compressed, opaque
and unrelated inputs were separate controls. The folder test recognized
one fixture under six names. The 117 references in the local catalog
had distinct sample digests. This small, known collection gives no estimate
of open-world false positives or universal format coverage.

## A · Ordinary first bytes and measured language loss

The [96 Pythia releases](releases.json) cover 24 steps on four training
trajectories from 14M to 160M parameters. The [collector](collect.py)
verified each checkpoint and read its beginning in order. A second test
requested exactly the 128-row ranges by public HTTPS. All 99 responses,
including three external releases, matched the saved prefix digests.
[Range receipts](evidence/ranges.json) cover 19,829,576 bytes, compared with
26,464,812,104 bytes of original files. We needed complete models to measure
ground truth.

The predictor estimates aggregate loss and token accuracy on the same
[192 synthetic support messages](../data/messages.jsonl) for every release.
A score in bits per byte is the summed negative base-2 log probability of
the true tokens divided by the total UTF-8 byte count. Next-token accuracy
asks how often the model's top token was the actual next token. The first
token is predicted from a fixed start token. No answers are generated for
these two metrics.

### Primary comparison

Each fold withholds one whole size **and** one alternating half of the step
grid from training. The evaluation subset is their intersection. Each fit
sees 36 checkpoints, each test sees 12 and all 96 get one prediction. The
input is 16 statistics of the first 128 vocabulary rows. That uses 0.063%
to 0.147% of each Pythia file. No labels, revision names, steps or hashes
enter the learned predictor. A four-seed, 16-unit tanh network estimates
two numbers. Normalization is fitted within each training fold.

| Approach | Loss error, bits/byte ↓ | Next-token accuracy error, percentage points ↓ |
| --- | ---: | ---: |
| Training mean | 0.555 | 4.33 |
| Metadata only | 0.553 | 4.26 |
| Linear ridge on prefix statistics | 0.238 | 3.03 |
| Neural network on prefix statistics | **0.190** | **2.98** |
| Same neural network with shuffled training targets | 0.894 | 7.02 |
| Same step in the other sizes, privileged information | 0.106 | 1.69 |

Errors are mean absolute errors across the panel. The neural model's worst
case missed by 0.601 bits/byte and its largest accuracy error was 8.98 points.
The 16-row and 2,048-row alternatives scored 0.167 and 0.210 bits/byte.
More initial bytes did not consistently help. The privileged comparison
uses measurements from the same training step in other sizes, deliberately
outside the proposed estimator's information budget.

**The strongest caution comes from training maturity.** Testing the original
fits only on steps 12,000 and later gave neural error 0.188 versus 0.437 for
the training mean. But that mean includes untrained models. After seeing
the primary results we repeated the experiment fitting and scoring only
the 44 later checkpoints, keeping the original fold memberships. The mean
scored 0.079, the neural model 0.072, linear ridge 0.046 and metadata alone
**0.027**. Within one size on later checkpoints, the mean also beat the
neural model, 0.013 versus 0.016. A signal across a training run does not
justify grading a finished release from its first few bytes.

### Transfer to unrelated releases

A fresh fit on all 96 Pythia checkpoints predicted three unseen releases.
Both the tokenizer and the stored vocabulary projection can differ. These
are descriptive stress tests. Three files cannot establish calibration.

| Release | Predicted bits/byte | Observed bits/byte | Predicted top-1 | Observed top-1 |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 1.553 | 1.477 | 12.37% | 16.00% |
| SmolLM2-360M | 1.469 | 1.471 | 13.07% | 17.31% |
| Qwen2.5-0.5B | 1.664 | 1.513 | 14.28% | 12.70% |

[Raw per-message aggregates and prefix features](evidence/panel.jsonl)
· [All folds, controls and forecasts](evidence/estimates.json)
· [Example HTTPS range forecast](evidence/example.json)
· [Auxiliary frozen Theta-3B design](THETA-PLAN.md)

## B · Deliver lower precision across every layer first

A cooperating publisher sends signs, block maxima and coarse magnitude
codes for all matrices. Later stages refine them. Exact residuals and
escapes restore every BF16 bit. Vectors and original file headers are
sent intact. The receiver constructs a fresh model from the config, then
fills all parameters using only the supplied stages.
[Design choices](DESIGN.md) · [Wire format and proof](WIRE.md)

The table counts **agreement with the full model**, including its mistakes.
Each step is conditioned on the actual previous text, so agreement is easier
than reproducing an entire free-running answer. A uses FP32 computation for
cross-release measurement. B uses BF16 computation for every comparator.

| Release | 4-bit preview | 6-bit preview | 8-bit preview | Uniform 8-bit | High byte only |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M · 2,744 decisions | 37.03% | 80.17% | 89.47% | 89.18% | 0.55% |
| SmolLM2-360M · 2,744 decisions | 41.80% | 81.45% | 87.21% | 88.19% | 0.00% |
| Qwen2.5-0.5B · 2,724 decisions | 47.65% | 87.44% | 97.28% | 97.14% | 1.36% |

The high-byte control zeroes the low byte of every matrix word. Uniform
quantization is an idealized fixed-rate baseline at equivalent block
overhead. It sometimes wins. The proposed stream supports exact delivery
of the original after preview. Every complete stream above matched its
original SHA-256. [Per-decision IDs, byte counts and results](evidence/stages/)

**Timing matters.** The 135M checkpoint was 269,060,552 bytes. The reversible
stream was 200,110,154 bytes. The 8-bit preview needed 138,783,176 bytes,
51.6% of the original but 69.4% of the stream. A [first loopback trial](evidence/initial-timing.json)
at 50 Mbit/s finished eight prompts about 5 seconds before the transfer
ended. Unpaced trials missed the deadline. A separate paused request
proves prefix-only execution and provides no evidence of a speed advantage.
These measurements include verification, construction and inference.
Timing depends on hardware, other jobs and available bandwidth.

### Continuous HTTPS timing replication

In [12 additional unpaused trials](evidence/timing.json) on a shared CPU,
a separate worker concurrently verified the received prefix, constructed
the model and scored the first eight prompts. We counted a result as early
only if it returned before both the last server write and the last client
stage timestamp. All prefixes gave the same top-token IDs as the separate
offline evaluations. Each complete model was verified again.

| Stage | Rate | Early results | Median processing | Median lead |
| --- | --- | ---: | ---: | ---: |
| 4 bits | 50 Mbit/s | 3 of 3 | 6.62 s | +13.94 s |
| 8 bits | 50 Mbit/s | 3 of 3 | 5.33 s | +4.48 s |
| 4 bits | Unpaced | 0 of 3 | 6.49 s | −6.02 s |
| 8 bits | Unpaced | 0 of 3 | 7.77 s | −7.51 s |

The ideal break-even rate is eight times the remaining bytes divided by
processing seconds. The 8-bit stage left 61,326,978 bytes, giving about
92 Mbit/s at the median paced processing time. This is an estimate under
a constant payload rate. The experiment excludes publisher encoding,
preinstalled configuration, tokenizer setup and connection establishment.
It does not support a universal rate or latency guarantee. The separate
paused control and damaged-stage checks are also in the record.

The [primary 3B test](PLAN.md) and [Theta comparison](THETA-PLAN.md)
are separate runs. The numbers above describe the smaller releases only. See the plan
for the primary targets.

## D · Exact results without a custom model format

A downloader can ask an ordinary server for selected byte ranges. With
trusted range digests and a public test set, [four live Pythia downloads](RANGES.md)
reproduced all 2,744 full-vocabulary next-token decisions per model after
70.04% to 84.42% of each file. Each model also reproduced its four-way
routing scores after 24.35% to 60.65%. All four always chose A on the
routing task, so task accuracy was just 25%. The experiment establishes
which weights were needed for fixed computations. It leaves questions
about speed, free-form generation and arbitrary files open.

## A restricted proof and a general limit

When hidden vectors are already exactly known, [integer projection bounds](certify.py)
can certify a four-choice answer before the complete final layer arrives.

| Precision | Received readout bytes | Preview agrees / 192 | Strictly certified / 192 |
| --- | ---: | ---: | ---: |
| 4 bits | 4,352 | 171 | 0 |
| 6 bits | 6,400 | 187 | 0 |
| 8 bits | 8,448 | 191 | 112 |
| Exact | 12,488 | 192 | 192 |

The original four BF16 rows occupy 16,384 bytes. The exact real-valued
winners matched all 192 stored FP32 choices. Among the 112 input decisions
certified at 8 bits, 102 matched the intended task label and **10 were
wrong**. A certificate settles what this particular function will choose.
It cannot settle whether that choice is correct. The guarantee excludes the
backbone, alternate prompts and arbitrary model behavior. A separate
pair of valid files shares 343 of 344 bytes and chooses opposite labels.
[Proof](WIRE.md) · [Per-input certificates](evidence/projection.json)
· [Independent-review demonstration](evidence/review.json)

## Can the server learn which weights matter to a private input?

A [follow-up test](PRIVACY.md) fixed the refinement order using 128 separate
public examples. It reached 95% certificate coverage by 11,888 bytes, compared
with 12,488 in natural order and 11,628 for input-specific requests. A
continuous public transfer needs no user-specific block requests. Its order
table adds 128 bytes to the complete stream. This result assumes complete
hidden states and an honest publisher in a local simulation.

## Reproduce from the repository root

The following commands need Python 3.11+ and NumPy. They work offline.

```bash
python -m progressive.audit
python -m progressive.explorer --check
python -m progressive.guard_trials
python -m progressive.forecast
python -m progressive.analysis
python -m progressive.stages
python -m progressive.dependencies
python -m progressive.certify
python -m unittest discover -s tests -p "test_progressive.py"
```

For the signed demo, install `python -m pip install ".[review]"` and run
`python -m progressive.review_demo`. For a pinned environment use
[the experiment requirements](../requirements.txt) with Python 3.12
and the CPU PyTorch build described in [reproduction notes](../REPRODUCE.md).
Run expensive jobs into new directories. Fix BLAS to one thread for the
small regressions. All heavy model loads are local with remote code disabled.

**Opt-in downloads** are explicit. The first example fetches 410,168 bytes.
The integration trial fetches three public files totaling about 135 MB.
The range replay fetches about 20 MB. The full panel downloads about 26.5 GB
plus metadata, removes temporary Pythia weights as each case finishes, and
keeps the three external release files. Rerun the same command to resume.

```bash
python -c "from pathlib import Path; Path('runs').mkdir(exist_ok=True)"
python -m progressive.forecast --download
python -m progressive.guard_trials --download --out runs/https.json
python -m progressive.ranges --download --cache runs/prefixes --report runs/ranges.json
python -m progressive.collect --download --models runs/models --out runs/panel
python -m progressive.analysis --panel runs/panel/panel.jsonl --out runs/scores.json
```

To fetch the pinned 3B releases,
use `python models.py runs/models --download --only SmolLM3-3B theta-3B`.
They require about 21 GB in addition to the smaller checkpoints. The next
commands reuse local files. CPU execution can take hours.

```bash
python -m progressive.benchmark --models runs/models --names SmolLM2-135M SmolLM2-360M Qwen2.5-0.5B --out runs/stages
python -m progressive.benchmark --models runs/models --names SmolLM3-3B --out runs/stages --memory-stages 2
python -m progressive.loopback --models runs/models --out runs/timing.json
python -m progressive.theta encode --models runs/models --cache runs/prefixes --out runs/theta
python -m progressive.theta score --features runs/theta/theta.jsonl --out runs/theta-results.json
```

The four stage bodies are temporary files. `--memory-stages 2` keeps the first
two in RAM, trading about 2.4 GB of disk space for memory on the 3B model.
Allow substantial working memory in addition to the 6.15 GB model. The
reconstruction, comparisons and CPU times are machine-dependent experiments.
This repository publishes measurement records and checks of their internal
consistency. Independent reproduction requires the pinned inputs.

### Evidence explorer

Use `python -m progressive.explorer` to rebuild the standalone HTML from
the evidence. Its four views are replays of stored results. They never
inspect a visitor's files. The optional headless test uses the Playwright
Python package and an existing Chromium installation. For example, on
Linux run `python progressive/web/check.py --chromium /usr/bin/chromium`.
The test renders the HTML in memory and checks four viewport sizes,
navigation, slider values, keyboard input and zero network requests.
