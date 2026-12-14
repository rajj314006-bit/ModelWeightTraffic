# What it means for a model to form

There are three useful spaces in this experiment.

1. **Parameter space.** A tensor tuple and a canonical byte representation give an exact equality check against a trusted target. The architecture and label map must also be recorded.
2. **Theta space.** An encoder maps a named and shaped model state into a sequence of latent vectors. This can support retrieval. The coordinates, pooling rule and tensor order affect the answer.
3. **Behavior space.** Fix a suite of requests, service configuration and metric. A model is now a vector of outputs on those requests, or a collection of conditional distributions if it samples. This is the space that directly answers a prediction question.

Observed traffic need not contain a parameter tensor. We therefore distinguish a published object in transit, a model constructed by a declared computation at the receiver, and an approximation fitted to service decisions. We never reinterpret TLS ciphertext, TCP segments or arbitrary bytes as floating-point model weights.

## 1. The observation interface

All request/reply experiments use a controlled service on loopback. The application boundary sees HTTP messages after TLS and message reassembly. The HTTPS fixture binds only to an ephemeral port on 127.0.0.1 and verifies a locally generated short-lived certificate. The in-memory mode uses the same body serializer and validator.

A synthetic client issues POST requests to `/v1/queue`. The compiler validates the envelope, checks a body limit, rejects duplicate JSON keys, accepts only registered ID/text pairs, and joins each successful response by ID. Missing responses are never treated as negative labels. Its intermediate representation is a typed record.

```text
Event(sequence, feature_key, answer)
sequence      nonnegative local order
feature_key   identifier in the approved registry
answer        integer 0 through 3
```

Request text stays in the synthetic registry. The intermediate record contains no logits, model weights, raw HTTP body or executable code. For private inputs, avoid content hashes such as these synthetic IDs. Generate opaque per-purpose identifiers and restrict access to the raw records and derived features. A real stream also needs a defined clock, late-event policy, correlation across retries, model/configuration versions and a retention policy. Summarize a streaming response only at a valid application boundary.

The length control uses identical request bodies and equally long response bodies, under a different output-code mapping. All 896 answer codes change. An observer restricted to the two application lengths has exactly the same input in both runs. TLS can expose timing and record lengths. These were neither matched nor used for prediction.

## 2. The labeling service

The primary local SmolLM3-3B service is restricted to a single four-way decision. Section 12 covers a separate full-vocabulary experiment. The system instruction, prompt serialization and answer IDs live in `src/backbone.py` and `data/model.json`. The chat template disables thinking. The task is billing (A), delivery (B), technical support (C) or returns (D).

For each prompt the frozen BF16 backbone outputs a 2,048-dimensional final hidden vector h. A FP32 score is calculated from the four corresponding rows of its tied output embedding, token IDs 32 through 35. Greedy maximum determines the response. The dataset builder caches the common prefix and stores the hidden vectors locally. The projection is checked against the recorded service labels. The published service readout was detached for analysis as a four-row matrix. Its coordinates are meaningful only with the same feature basis.

The original 896 requests comprise 128 training intents, 32 independent reference intents, 48 test intents and 16 mixed intents. Each has four phrasings. Test intent IDs are disjoint, but training and testing intentionally share domain concepts. The service labels are separate from the author's intended topic labels. Example templates and vocabulary can make performance easier than a live deployment. The synthetic mixed set has no single intended topic. No external data were used to fit a classifier.

## 3. Compiling decisions into a local head

For the shared-feature case, the observer can compute h with exactly the same model, prompt and tokenizer. Much of its predictive power may come from the representation itself. Access to those vectors is privileged. If this access exists, executing the native service locally may already be the best way to evaluate it. The synthetic experiment isolates the role of the output layer.

For the independent alternatives, the client can use MiniLM or Qwen3 embeddings of request text. Each fits a head in its own coordinates. No teacher activations or soft targets enter these solves. The MiniLM path uses masked mean pooling. Qwen3 uses the normalized last token after a fixed instruction. The character baseline uses word-boundary character 3-5 grams and a vocabulary built from the training set.

With unit-normalized features X, the labels are four-way one-hot vectors minus 1/4. We estimate a no-intercept head. Here T denotes transpose.

```text
minimize ||X W^T - Y||_F^2 + 0.1 ||W||_F^2
W = solve(XX^T + 0.1 I, Y)^T X

P initially equals 10 I, W initially equals zero
q = P x
g = q / (1 + x^T q)
W_next = W + (y - W x) g^T
P_next = P - g q^T
```

The recurrence follows the rank-one inverse update. The batch solve uses canonical sample order. The online solver sees one valid event at a time. Calculations use FP64, then weights are cast to little-endian FP32 for digest comparisons. The inverse costs O(d²) storage and the rank-one update costs O(d²) per pair. For d = 2,048, P occupies 32 MiB. The head itself occupies 32 KiB. For a shorter moving window the dual solve is often preferable.

There are two compilation steps. The first converts HTTP messages into typed data. The second uses `torch.export.export` and `torch.compile` with Inductor and full graphs. The lab exports the update and scoring operations plus a fixed-size 4 by 112 token version of the language model with the four-answer projection. Exported text graphs are in `results/`. Compilation checks cover fixed shapes. Accuracy and runtime are environment-dependent.

## 4. A full-model constructive example

The compact learner is a one-block causal transformer with 256 tied byte embeddings, 128 positions, width 128, four attention heads and a 512-unit feed-forward layer. Its entire persistent inference state consists of 16 tensors with 247,680 FP32 parameters. The code and initialization are local and public. The teacher answers supply supervision, never the teacher's own weight set.

Each example has start byte 2, UTF-8 ticket bytes, line feed and the answer byte A-D. The objective is mean next-byte cross entropy on the ticket and line feed plus twice the mean answer-byte loss. Padding is excluded. The input window in training has 96 slots. The reported bits per byte and next-byte matches exclude the start marker, delimiter, letter and padding. A held-out comparison always conditions both models on the same true prefix. It is not a comparison of two freely running generations.

The offline producer uses the first seeded training order, batch size 32, AdamW at 0.002 with 0.01 weight decay, gradient norm cap 1, CPU, no dropout and one thread. It commits a target at epoch 8. A separately initialized receiver processes the first pass over HTTPS and replays its admitted local pairs eight more times. Every state is hashed. The published reference file is used to audit behavior only after these measurements. The watcher requires the target hash alone and can run a user-selected probe at a match. The negative control changes only the model seed from 431 to 432.

The weight digest covers the inference parameters. It does not commit the optimizer state, RNG state, code, history, token meaning or next update. For a resumable training checkpoint those would need additional commitments. Cross-host bitwise reproducibility is not guaranteed.

## 5. What Theta receives

Theta-3B is the released 3,267,324,544-parameter weight-space model. It consumes coherent tensor states and conditioning, not network message bytes. We used the official inference pipeline, FP32 on CPU, one padded window per call and the posterior mean. Tensor names and shapes use the release's local LAPE table. No external embedding service is invoked. A small compatibility flag tells Transformers that ThetaConfig cannot be constructed without its required arguments.

| Encoded object | Valid tokens | Values per latent | Comparison scope |
|---|---:|---:|---|
| Entire compact language model | 1,548 | 128 | Serialized layers in the same order |
| Four SmolLM3 rows or a fitted head | 32 | 128 | 4 by 2,048, score.weight |
| Qwen3 independent readout | 16 | 128 | 4 by 1,024, classifier.weight |
| MiniLM independent readout | 8 | 128 | 4 by 384, classifier.weight |

A 256-weight token may contain zero padding. A mask marks valid coordinates. The descriptors keep only valid token rows after encoding the required 2,048-token window. Even a tiny head therefore incurs the cost of the large padded network. For the full small model and both independent heads, the decoder receives a zero-valued template for layer metadata. Cached valid-token descriptors alone do not suffice to replay an arbitrary padded decode.

The pooled descriptor averages the valid latent rows as in the published notebook. The ordered descriptor vectorizes the entire aligned latent matrix. Contrast preprocessing subtracts the mean across output rows at each aligned position. The score-profile comparator centers logits on 128 fixed reference inputs. Cosine is the normalized dot product. These choices are tested on known aligned heads. Comparing parameters across incompatible tokenizers, hidden bases or layer orders is unjustified.

The 24 code strings enumerate all permutations of ABCD. A string gives the output for each original class in order. BCDA means A becomes B, B becomes C, C becomes D, and D becomes A. Each query permutes a learned head. Matching compares it to all permutations of either the true service readout or a head fit on the disjoint reference split. The candidate with largest cosine is selected. We measure the selected code map and also the resulting fidelity to the intended service on held-out prompts. The stored arrays include the complete 24 by 24 matrices. Exact contenders share the same architecture and input distribution. A nearest neighbor always exists even when the correct model is absent.

Post-hoc refinement follows the released notebook with ten Adam steps at 0.05 on the entire padded latent window. The frozen decoder predicts weights. The loss is the sum of masked squared errors divided by the masked squared magnitude of the original tensors. The optimization has access to every original parameter, and no test labels. Activation checkpointing trades more computation for lower memory. A zero-valued architecture template is used for final decoding.

## 6. Statistical checks and their limits

- For the labeled internal set, resample intents within each of the four authored topics 20,000 times. Retain the four phrasings together. The reported 95% intervals are percentile intervals, conditional on these prompts and this fitted system. For paired comparisons, the same sampled intents are used for both predictors.
- The 64 sample orders are repeated permutations of the same 512 training events. Their 5th and 95th percentiles summarize order sensitivity. They are not population confidence limits. For the four Theta trajectories, complete-data duplicates are counted once. The smaller prefixes overlap.
- The 1,999-permutation experiment shuffles blocks of four training replies, preserving each block's internal structure and overall label counts. The plus-one p-value is conditional on the block-exchangeability null. The other shuffled heads in the weight-space analysis are separate controls. They are not a calibrated field false-match sample.
- Two external tests use the pinned Bitext hybrid synthetic dataset. The first chooses 16 unique instructions per intent after a deterministic SHA-256 ranking. The second excludes the first sample and chooses another 32 per intent using a new ranking. The 864-prompt analysis resamples 27 entire intents 20,000 times. The two samples share an intent inventory and are not independent datasets. Apparent external robustness can reflect a frequent fallback choice. Report macro recall and class counts.
- For a set-valued prediction, score a candidate letter by the difference between the maximum fitted score and its own. For each of the 32 reference intents, keep the worst true-label difference among its four phrasings. At nominal 90% coverage take the 30th smallest such value. Include every candidate within that gap. A singleton is an actionable prediction under this experimental rule. The service is deterministic and the splits were designed to differ, so no exchangeability guarantee is claimed.
- For a known original and candidate head, center the scores and fit a positive scale for the candidate on reference inputs. On a given test input, if the original top-two gap exceeds twice the maximum absolute score discrepancy, that choice must be preserved by the triangle inequality. This is a sufficient, finite-probe result requiring both heads. Uncertified does not imply wrong.

## 7. Sequential predictions and change monitoring

At event t, make the prediction from the request and previous responses only. The cumulative ridge forecaster uses all prior observations. The rolling one uses the last 64. The vectorized evaluation exploits the strict lower triangle of the Cholesky factor and is cross-checked against independent prefix solves. Its 32 orderings reuse the training intents. Report it separately from unseen-intent fidelity.

A fixed head fitted on the 128 reference pairs is another prior predictor. A separate, cheap baseline chooses the code permutation with most matches on the previous 64 events. A finite mapping test can help when a label wrapper is the only plausible change. It cannot diagnose arbitrary semantic drift.

For the exploratory monitor, define a mistake as a reply differing from the fixed predictor. Let H = 512 and choose a hypothetical conditional error ceiling of 0.25 and an alternative of 0.75. For each possible start time, a component holds its initial value until that time. It then triples on each mistake and divides by three on each match. Average all H components. The recurrence, before numerical conversion to logs, is

```text
A_0 = 0
r_t = 3 if a mistake, otherwise 1/3
A_t = (A_(t-1) + 1) r_t
E_t = (H - t + A_t) / H
```

If the conditional mistake probability never exceeds 0.25, the expected one-step multiplier is at most one. The mixture is a nonnegative test supermartingale starting at one. Ville's inequality bounds the probability of ever reaching 100 by 0.01 during that horizon. The proof requires the conditional assumption. A low aggregate error rate does not suffice.

The first aggregate monitor missed many A/B swaps. The exploratory follow-up allocates half its mass to the aggregate process and 1/8 to each of four queue-specific processes. Each specialized process uses multiplier one outside its predicted queue. The predicted queue must be known before seeing the response. This requires the conditional error bound for each active queue given the past. We compared both methods on 256 new orders, offsets 1024 through 1279, of the same input set. This follow-up is not an independent deployment evaluation. The two families of null simulations with 8,192 independent Bernoulli sequences each check the implementation under the stipulated null, not the validity of the assumption.

The alert indicates disagreement worth investigating. If no repeated conditional error model is defensible, use descriptive error rates with predeclared review points. Keep a reference suite with rare labels and mixed intents. Recalibrate with a new independent split after changing prompts, routing, feature version, label policy or decision rule. An alert must never authorize an automatic deployment or attribution decision.

## 8. Exact identity in a transfer

The receiver starts with an independently pinned list of byte lengths, whole-file SHA-256 values and an exact safetensors layout. It reads fixed amounts from its own client after HTTPS reassembly. It tracks complete tensor ranges provisionally. Too many bytes, an early end or a digest mismatch aborts the receipt. No new tensor table is accepted from an unknown payload. All files must verify before a release is considered present.

- **Transport identity** is the file digest plus expected length, under the trust policy for that manifest. The same tensors can have different file digests under different serialization.
- **Tensor identity** is a local versioned convention. Sort tensor records by UTF-8 key. Each record stores name, dtype, shape and SHA-256 of its declared contiguous bytes. Hash canonical JSON with sorted object keys, compact separators, ASCII escaping and the domain prefix `weight-manifest-v1` followed by a NUL. The small head and byte-model hashes use separate canonical formats in `src/fit.py` and `src/byte_model.py`.
- **Loaded state** was independently recomputed with the live module’s contiguous CPU tensors before and after local inference. SmolLM3 saves its tied output matrix once. The measurement verifies the extra in-memory alias really shares storage. State digests describe stored inference tensors, including registered buffers. The tokenizer, external preprocessing, source code, adapter version and runtime policy require separate checks.
- **Remote execution** is outside this lab. A receipt from a downloader says nothing about which model a separate process used. Trusting a process to report its own state does not establish a remote guarantee. A stronger system would need a trusted verifier, a fresh measurement tied to the request and result, and coverage of the actual executable, device, routing path and model/configuration state. The public hashes in the lab are provenance evidence, not a publisher signature.

## 9. Why identification can be impossible

For any vector v, replacing four rows W by W + 1 v^T adds the same scalar to each logit. Every probability under softmax is unchanged. A nonzero positive scale also preserves argmax whenever ties are treated consistently, although it changes probabilities. Within the byte model, the feed-forward layer can reorder hidden units if both sides of the layer are permuted together. This preserves the mathematical function despite a different byte representation.

For the 512 by 2,048 training feature matrix, the measured rank is 512. The null space has dimension 1,536 per output row. We projected a seeded random perturbation onto the space orthogonal to all training features. It preserved the training scores to numerical roundoff yet changed 24 of 192 test choices. This counterexample uses the known original to demonstrate ambiguity. It does not estimate how often a natural alternative model would behave that way. Section 16 describes a separate, targeted counterexample that uses all test inputs to change all 192 decisions.

Conditioned on the fixed requests, the sequence of 512 four-way replies alone can carry at most 1,024 bits of information. This does not prevent choosing from a small registered set, replaying a completely specified training recipe, or receiving a checkpoint separately. It prevents general claims of unique recovery of arbitrary high-dimensional weights from those replies.

## 10. Adapting the design

For another service, define what counts as behavior before fitting anything. Examples include a tool name, schema validity, refusal category, next-token distribution, response length bucket and measured task success. Separate service versions and cap retention. Build negative controls and disjoint topic splits. Compare a simple baseline, a behavior profile, a learned predictor and a Theta descriptor only when appropriate weights exist.

For stochastic behavior, pin prompts, tokenization, truncation, retrieval, decoding mode, temperature, top-p, tool state and other declared variables. Collect repeated completions under the operator’s authorization. Evaluate held-out distributions and task-specific losses with uncertainty. A failure to find a discrepancy is not evidence of identical parameters. Model families, hardware, prompts and configurations can move together.

A direct trace-to-Theta mapper would require paired **owned training runs** with checkpoints, matching traces, comparable tensor coordinates and behavior labels. Train and evaluate on disjoint model lineages. Return a candidate distribution or abstain. Compare to behavioral retrieval under unseen policies. No such universal mapper is claimed here.

## 11. How a nearest candidate becomes a prediction

The known-policy comparison has two access levels. In the first, train an
ordinary 4 × 2,048 query matrix on the admitted stream. Form the reference
catalog separately using 128 disjoint, labeled messages. For each reference
permutation, compute cosine against the candidate in the same representation.
Choose the highest-ranked reference and directly apply that reference head
to new input features. The trained query, the selected reference and the
original service are different predictors. A wrong retrieval can damage a
strong query. A correct retrieval still inherits the reference head's errors.

The second level is a paired regression test. It requires extra knowledge of
the baseline service's answer on each observed request. Maintain a family of
24 bijections. For a baseline code a and new code b, increment the mismatch
count for every map f with f(a) different from b. Discard maps that exceed a
fixed total budget, zero here. A singleton gives a compatible configuration,
an empty set rejects the family, and multiple survivors leave the choice
unresolved. Three distinct baseline symbols force all four outputs if the
pairs are consistent. A unique hypothesis at one step can be contradicted
later. A nonzero budget is a user-specified tolerance with no confidence
interpretation.

In the follow-up survey we permuted the same 512 tickets in 256 orders with
offsets 2048–2303. The revised prompt comes from a new SmolLM3 inference run.
The switch changes the response wrapper at event 257. The shuffled stress
test uses a fixed index permutation on each order. For a small demo prefix
the shuffle applies only within that prefix. Controls across sample sizes
need not form one nested stream. The mixed topics and held-out test answers
do not set the budget or the reference mapping.

There is an important access distinction for the predictions reported after
the paired check. The rule uses signatures for the observed messages. For
new requests a separate classifier must provide a candidate baseline answer.
The lab uses either the independent 128-example shared-feature reference or
a Qwen3 head on those same 128 calibration examples. Neither receives the
actual reply on the new request before scoring.

## 12. Free-text behavior

An additional, separately specified experiment uses 704 of the same synthetic
requests. For training take 512 with 128 distinct intents. For scoring take
192 belonging to 48 disjoint intents. The prompt requests an English subject
of at most seven words. This is a style instruction. We made no hard
vocabulary mask and kept every generated response. SmolLM3 used the local
chat template, thinking disabled, BF16, SDPA, left padding and batches of 32
grouped by input length. We checked that every emitted token through EOS or
a cap of 12 **model tokens** was the argmax of the full raw logit vector.
We omitted EOS and any subsequent padding from the returned string. The
model token IDs and decoded text are in the service fixture.

The endpoint is POST `/v1/subject`. Its JSON response consists of an ID and
a subject string. The compiler accepts each registered request once, checks
the response type, status, ID and byte limits, and emits a record with the
sequence, feature key and first 32 UTF-8 reply bytes. The same data are
served in memory or over TLS 1.3 loopback. The fit receives the ticket text
and those bytes. SmolLM3 token IDs, hidden states and output rows do not
enter this loss. The control changes exactly one byte of the first reply
before serving the 512 fixtures, keeping its length unchanged. The receiver
reuses its admitted copies for all later passes.

A second release of the same one-block byte model begins with seed 431.
Each sample contains byte 2, the UTF-8 ticket, line feed, up to 32 answer
bytes and stop byte 3. It uses 128 input positions and shifted targets. The
loss averages cross entropy over answer and stop positions only. The same
optimizer, learning rate, thread setting, batch size and first training
order apply for 12 epochs. The separately initialized observer checks the
target at initialization and after every update, 193 possible states in
all. Theta encodes the target's 16 tensors and decodes with zero-valued
placeholders. No latent refinement is used for this release.

There are three intentionally different lengths. The source service caps
generation at 12 SmolLM3 tokens. The local learner models at most 32 bytes
of subject and a stop marker. Free-running evaluation compares the first
12 bytes, respecting earlier stops. A byte prefix need not end at a word or
UTF-8 code point boundary. Exact values therefore use hexadecimal strings.

- **Fixed context.** Provide the actual subject prefix from the source on
  every step. Compare the predicted byte to the next observed byte and
  report average negative log probability in bits. We score neither the
  stop marker nor padding. A second comparison counts the number of
  predictions identical to the small release at the same positions.
- **Free generation.** Start immediately after the ticket and line feed,
  with no observed subject bytes. Recursively choose the top byte. End
  early at byte 3 and compare the resulting byte strings exactly. The
  service and the compact release are separate references. This is a strict
  prefix test and does not assess semantic quality.
- **Baselines.** Shift the request sequence cyclically by 48 positions for
  a context control. The response n-gram model backs off to the longest
  available prefix suffix of at most four bytes, with a uniform total
  pseudocount of one over 256 possible bytes. It sees no request. For a
  separate baseline copy the training response whose independent frozen
  Qwen3 request embedding has the highest cosine to the new request. Only
  the copying baseline uses these extra embeddings.

## 13. Browser implementation and verification

The standalone HTML contains no external libraries and makes no inference
requests. Its free-text and queue models are executed in JavaScript with
128 hidden features, four heads, one causal layer, pre-normalization,
approximate GELU and tied input/output embeddings. The page parses an exact
ordered tensor schema and checks SHA-256 with Web Crypto before use. It
caches key and value projections within one prefix. With only one attention
block, those projections depend on the current input token and absolute
position. The browser uses IEEE double-precision accumulation in several
places followed by single-precision storage. PyTorch uses its own CPU kernels.
A rounded tie can change an argmax even at the same weights. The diagrams
report the measured PyTorch results. The verification script checks the
separate JavaScript counts. On systems restricting local scripts or Web
Crypto, use a secure context or the Python lab.

The interactive readout uses the exact stored BF16 input vectors, recovers
their FP32 representation, normalizes in double precision and computes
a dual Cholesky factor of the growing Gram matrix plus 0.1 I. Compensated
sums reduce rounding differences. Every selection processes fresh JSON
fixtures and recomputes the local weights and decisions. Only an exact
fingerprint selects a stored Theta descriptor. The browser ranks the
24 references directly from their actual ordered latent arrays and a single
original reference matrix. Candidate weights for the raw comparison differ
only by row order. Checks cover all four replay settings at all seven sizes.
The demo includes both data and reference hashes, so its own success is a
consistency check. Security-sensitive deployment needs a separate trust root.

## 14. Compiler and transport choices

The word compiler appears in several unrelated systems. Here it means a
fixed transformation from a validated application exchange to typed
operands, followed by an actual graph compiler for tensor computations
[24, 25, 32 in SOURCES.md]. LLMCompiler schedules parallel tool calls [33].
Meta's LLM Compiler models focus on compiler IR and code optimization [34].
Neither is needed in this design. A message never supplies executable code.

The measured endpoint is HTTP/1.1 over TLS 1.3. In HTTP/2 and HTTP/3 a
single connection can carry many request streams [35, 36]. An authorized
gateway should deliver completed application events with stable correlation
keys. A connection or TCP segment is an unsuitable unit of supervision.
Separate token-stream chunks from final responses and define handling for
cancellations, retransmission and retries. Pin the training program, library
versions and hardware when exact reproducibility matters [37]. The distinction
between true and generated prefixes follows the sequence-evaluation problem
discussed by Bengio and colleagues [38]. These models use teacher forcing
during training.

## 15. Follow-up checks for text and class labels

Two additional exploratory checks were developed after the original
protocol. The fixed word and byte-substring baseline in
[the stream guide](docs/STREAMS.md) uses 1,024 dimensions and the same
0.1 ridge penalty. A batch publisher fits all 512 text and code pairs.
`scripts/text_replay.py` independently receives the pairs in the first
registered permutation over loopback TLS. It checks the initial state
and every update against the batch target. At a match it immediately
scores 192 new requests. The repeated backend runs reached the same
FP32 matrix. Their 109/192 decisions matching SmolLM3 put the result above
the fixed-D count of 86 and below the earlier fitted-vocabulary character
baseline at 128. This feature map is intended for integration tests and
small local experiments.

`src/writing_audit.py` examines the free-text results after scoring.
Only 14/192 test titles had a 12-byte prefix that appeared anywhere in
training. One entire test title also appeared in training. The most
frequent training prefix, `Can I Return`, occurred 11 times. Predicting
it unconditionally matched 8/192 test prefixes. The small learner and
the response n-gram baseline each matched zero. Nearest-neighbor copying
matched one. This strict binary metric can reward a formulaic opening
and does not judge writing quality.

Teacher-forced byte accuracy tells a different story. The local model
chose the observed next byte at 1,216 of 5,137 positions. The n-gram
baseline achieved 2,430. Shifting the input tickets while keeping the
actual subject prefixes reduced the small model's result to 1,123.
At the first byte, before any answer prefix was present, the corresponding
counts were 29, zero and 25 out of 192. The conditional learner used
some input information without reproducing the teacher's text reliably.

For an exploratory paired sensitivity analysis we sampled 48 whole
held-out intent groups with replacement 20,000 times (seed 67143). Each
group keeps all four templates and all their byte positions. In each draw
we divide the sum of paired differences by the sum of retained positions.
The receiver's log loss minus the shifted-request log loss was −0.149
bits/byte. The 2.5th and 97.5th percentiles were −0.255 and −0.051.
Against the n-gram baseline the difference was +0.045 bits/byte with
percentiles −0.250 and +0.323. These intervals describe resampling this
constructed collection. They cannot justify generalization to unrelated
traffic. We do not use a zero-width bootstrap interval for all-zero
rollout indicators. See [the audit](results/subject-audit.json).

## 16. End-to-end compilation and independent proof checks

`scripts/on_match.py` is a post-study integration test. Two receivers
train separately on the synthetic queue and subject fixtures. At a match,
the parent process freezes the current tensors. Each child verifies them
against the original release digest. The optional encoder and the compiler
use separate processes so their CPU settings and random state do not
alter subsequent optimizer steps. The parent resumes after the workers
finish. In the published positive runs, Theta covered all 247,680 scalar
weights and reproduced every FP32 byte of both 1,548 × 128 descriptors.
AOTInductor then produced a separate CPU executable per task. Each
served 192 fresh HTTPS requests. The alternative initialization and
one-byte perturbation triggered no workers.

[The summaries](results/on-match.json) include a `history_sha256` computed
for each run by concatenating the raw 32-byte digests in `trajectory.json`,
starting at initialization, then hashing the concatenation. The checker
reconstructs each of these hashes from the earlier training histories.
There were 145 + 145 + 193 + 193 states. The two identical descriptor
arrays are stored once per task in `byte-latents.npz` and
`subject-latents.npz`. The equal fingerprints and maximum differences
in the summary describe a second execution. Repeating that measurement
requires the pinned encoder. A verifier without Theta can check internal
consistency and the bytes in the archive.

The [finite-data proof](PROOFS.md#an-exact-obstruction-on-the-measured-smollm3-features)
is another post-study analysis. It uses the original native output rows
and all test features and could not be performed by a text-only observer.
Its projection and counterexample are excluded from every predictive
benchmark and catalog. The proof shows how exact non-reachability in
real arithmetic and high behavioral agreement can coexist. It says
nothing about all possible learning algorithms.

The browser stores the native matrix and the constructed witness in a
separate `rankProof` object. Only the certificate checker receives that
object. It reorders the BF16 training vectors to match the Python proof,
checks the SHA-256 of the 707-row integer minor and eliminates its
transpose modulo 65,521. Reduced products fit in exactly represented
JavaScript integers. A separate BigInt pass computes all 5,632 scores
for the two readouts, four classes and 704 inputs. The Node comparison
checks every winner, the smallest winning margin, the maximum score
errors, the determinant and rejection of an incorrect weight digest.
All evidence is bundled locally. A reader who needs provenance should
authenticate the release independently.


## 17. When a service intentionally returns all four scores

This follow-up asks how much information the reply provides when the
receiver already knows the final hidden features. A local TLS service
returns the request ID and four scores as decimal strings that round-trip
to the recorded FP32 values. The receiver checks IDs, order, types and
the score representation. It learns from 512 registered pairs. This
requires explicit application support and privileged feature access.

Before replay, an independent batch solver computes the minimum-norm
readout for the centered scores by singular value decomposition. The
online learner fits the same problem using a basis of incoming features.
[The proof](PROOFS.md#what-cooperation-changes) explains what part of a
linear map this can recover. A separate QR-based check in
[the verifier](proofs/verify.py) uses the raw features and recorded
scores. No test request contributes to the target or updates.

| Input to the same online rule | Exact target hit | Service matches on 192 new requests |
|---|---|---|
| Four centered scores | After pair 512 | 191 |
| Centered one-hot winner | None | 170 |
| Doubled centered scores | None | 191 |

The 513 checks include initialization. All three versions matched all
512 training decisions. Doubling the score targets doubled the readout
and left each winner unchanged. All three differed from the native
weights. The 182/192 result in the main study uses normalized features
and ridge regularization. The 170/192 arm above is the paired comparison
that keeps the feature scale and fitting rule fixed.

The largest absolute difference between a recorded training score and
the dot product of the stored features and native rows computed in
double precision was 1.43 × 10⁻⁵. After centering, the newly fitted FP32
head reproduced its recorded training targets to a maximum absolute
error of 4.72 × 10⁻⁸ or less. These two errors measure different steps.

[Theta-3B](SOURCES.md) encoded the entire learned 4 × 2,048 matrix
as 32 latent vectors of width 128. Two runs returned identical FP32
descriptors. The cosine with the native descriptor was 0.249435 in
order and 0.630808 after averaging. Decoding against an all-zero
template of the original shape preserved 166 of 192 learned decisions
and agreed with the service on 165. The [raw comparison](results/cooperative.json)
and [decoded weights](results/cooperative-theta.npz) make it possible to
check this loss directly. These counts measure agreement with one
service under a fixed four-way prompt. They say nothing about its
accuracy on other tasks or the uniqueness of its internal weights.
