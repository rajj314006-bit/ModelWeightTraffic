# Reproduce the experiments

For the download monitor, file-prefix studies and staged model transfers use [the separate reproduction guide](progressive/README.md). This page covers the event compiler.

This lab tests three ways a model and a network exchange can be related.
It uses the released **Theta-3B weight autoencoder**, **SmolLM3-3B** as
a local four-choice language service, and two releases of a complete **247,680-parameter
byte transformer** built here. Each network simulation uses registered
fixtures or a pinned public release served on IPv4 loopback.

For a visual walkthrough, run `make web` after installing NumPy
and safetensors. Open `build/weight-study.html` in a modern browser. It includes the complete small model states, computes a
fresh readout from in-memory messages, and compares measured Theta tokens.
For the findings and limitations, start with the
[research report](reports/traffic-and-model-weights.pdf).

| Question | Run | What counts as evidence |
|---|---|---|
| Does a specific new model actually form? | `python watch.py` | Compare the digest of every inference parameter after every update to the precommitted release. Probe the state immediately on a hit. |
| Can a local model reproduce the service? | `python demo.py --https` | Hold out whole intents. Report matching decisions, with the feature access level attached. |
| Can the mapping change while weights stay fixed? | `python monitor.py --change swap` | Predict before the reply, then accumulate mismatches. The alert is a prompt for review. |
| Was a specific checkpoint sent? | `python reproduce.py --out rerun` and inspect `rerun/results/transfer.json` | Verify size and bytes against trusted pins. Compare tensor records with a loaded module separately. |
| Can Theta identify the behavior? | Inspect `results/space.json`, `byte-space.json` and `text-space.json` | Compare aligned snapshots and check downstream choices. The mean embedding failed on a row rotation. |
| Which known policy is compatible? | `python recognize.py --fixture BCDA` | Contrast a forced nearest neighbor with a separate test against the original answers on the same requests. |
| Will it generate the same text? | Open **Free text** in the browser demo or use the `--whole` rerun | Compare top bytes at the same true prefix and independently chosen continuations. |

## Fastest start

Run commands from the directory containing this file. We used Python 3.12.14
on Linux x86-64. Create a fresh environment. Installation is the only step
below that may contact a package registry.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python demo.py
python demo.py --events 64 --https
python demo.py --stream rotate --https
python demo.py --basis qwen --https
python demo.py --basis independent --https
python monitor.py --change swap
python monitor.py --change rotate --memory
python recognize.py --fixture BCDA --events 512
python recognize.py --fixture prompt --events 6
```

The in-memory demo needs only NumPy. HTTPS adds the cryptography package
for a short-lived certificate that is trusted only by the local fixture
client. Nothing is installed into the system trust store. There is no
generic destination URL, packet capture, network scan or proxy.

- **shared** uses recorded final hidden states of the same SmolLM3 backbone
  under the same system prompt. This is a privileged observer. The fitted
  head is new. It matches 182 of 192 held-out choices, and its hash differs
  from the service readout. With 512 events, the recorded local head begins
  with `a978f4186977`. An exact match always compares all 64 hex digits.
- **independent** uses the text alone with all-MiniLM-L6-v2. It matches
  142 of 192. **qwen** uses a public Qwen3 embedding with one generic task
  instruction. It matches 156 of 192. These heads have different dimensions.
- **rotate** makes every service answer advance one letter, wrapping D to A.
  The demo reports matches to both the selected stream and the original
  service. Under shared features, the final rotated predictor agrees with
  the base predictor on 0 of 192 requests despite a pooled Theta cosine
  of 0.9879.
- **monitor** holds the reference model fixed. Its default simulation swaps
  A and B at request 257, with an order offset of 1024. The mixed rule
  crosses at 308. The aggregate rule does not cross. Try `--change fixed`,
  `--change prompt`, or `--change aligned-prompt`. The nominal error
  bound depends on a strong conditional assumption explained in METHODS.md.

These quick replays use measured arrays. They do not run the published 3B
checkpoints. The demo recalculates weights and predictions. It reports a
recorded Theta result only for an exact tensor fingerprint. If the numerical
environment differs, a cache miss is valid.

## Use a weight match to predict a reply

`recognize.py` accepts any permutation of ABCD, plus `prompt`, `switch` and
`shuffled`. The choice affects only the simulated service. The learner sees
the registered requests, shared features and admitted replies. The command
ranks 24 precomputed heads fit on 128 separate reference examples. A selected
candidate makes predictions before the evaluation code reads the 192 test
answers. An exact lookup uses the computed readout SHA-256. Theta comparisons
are omitted when the archive has no matching weight state.

The paired check in the same command has an extra input, the **original
service answers on the same registered requests**. It reports all rules
that could explain those paired observations within a total disagreement
budget, zero by default. It abstains unless just one rule survives. For the
`prompt` scenario in the first order, inspect `--events 3` and `--events 6`.
One initially compatible rule becomes impossible. This is a regression
check for a declared family. It cannot authenticate an arbitrary service.

## Watch a complete language model form

The following optional environment adds CPU PyTorch. The watcher itself
requires only NumPy and PyTorch plus cryptography for loopback TLS.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python watch.py --prefix "Where is my order"
python watch.py --different-seed
```

A separate builder trained eight passes and committed the reference at
update 128. The watcher receives 512 admitted pairs in batches of 32 as
they arrive and makes eight more passes over its local copy. It checks
initialization plus 144 updated states. In the measured environment, only
step 128 matches the reference. On that step the watcher runs the prefix
through the newly formed model and reports the next byte distribution’s
five leading choices and the top A-D choice at a line break. Use synthetic
text. Shell arguments may appear in local process listings or history.

The repeated pass schedule, initialization, optimizer, software stack,
architecture, order and floating-point behavior all matter. Seed 432
reproduced no digest. An exact-match event concerns the small learner.
It says nothing about the identity of the 3B system that supplied labels.
The compact learner is weak at routing even at its exact release.

**A separate free-text exercise** trains the same architecture on short
SmolLM3-generated email subjects, without the four-label restriction. The
learner sees UTF-8 requests and the first 32 response bytes. It predicts
bytes, so a limit can fall inside a word or Unicode character. See
`results/subject-evaluation.json` and the free-text section of METHODS.md.
The browser can run this second release and its Theta reconstruction on
new synthetic input. Only the 192 included examples have a SmolLM3 reply.

## Recompute and test

Use the same environment. A C++ compiler is needed for CPU Inductor.
The instructions use a fresh output directory and preserve bundled results.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py --out rerun --compile --whole
python proofs/replay.py rerun --compile --whole
```

- Omitting `--compile` skips the Inductor build. Omitting `--whole`
  skips training both compact models. Use `--memory` to avoid even
  loopback sockets in a cached run.
- The cached pipeline re-creates the synthetic messages, exchanges, ridge
  heads, controls, next-reply tests, sequential monitoring and comparisons.
  It uses recorded feature banks and service labels. It imports Theta
  latents and reconstructions only when the underlying weights agree.
- The optional whole-model path builds two targets and separately observes
  their training streams, each with its own negative control. The
  heavy reconstruction and refinement stages use matched cached outputs.
- `--resume` applies to a directory created by this experiment. Earlier
  stages are repeated, and completed Theta checkpoint encodings can be
  reused. Use the same snapshot folder and software on resume. Use a new
  directory if the numerical or model environment has changed.
- `results/*.aten.txt` are human-readable operator graphs. No compiled
  binaries, Python model pickles, private keys or third-party API credentials
  are part of the archive. Run Python with assertions enabled.
- To check all browser inference outputs against PyTorch, use Node 22 or newer
  and run `make web` then `python browser/verify.py`. This can take several minutes on CPU.
  Add `--quick` to verify the readouts, comparison tokens, integer proof and
  rejected input cases without running the byte transformers. Checks read the HTML records as data. The Python
  script runs the JavaScript in `browser/`. The full replay on the original
  host used Node 24.22.3.

## Rebuild with the actual pretrained checkpoints

Only the following explicit opt-in command downloads the model snapshots.
They total 22.28 GB in decimal units. Allow additional space for Python,
model and compiler caches, and outputs. Use a CPU with suitable BF16
support and sufficient RAM. The measured environment allowed 16 GiB with
memory-mapped files. More RAM reduces paging. Full CPU runs can take hours.

```bash
python models.py ./models --download
python models.py ./models
python reproduce.py --out fresh --full --models ./models
python proofs/replay.py fresh --full
```

The verifier pins repository revisions, byte lengths and SHA-256 and checks
the layout of each model file used for a streaming receipt. Downloading an
already present mismatched file will not silently repair it. Use a new
directory. The full run disables remote model code and opens no nonlocal
inference connection. It executes each expensive stage in a separate process.

For a short *real* Theta run on a few stored heads, use an empty destination.
This command requires only the Theta snapshot among the large models.

```bash
python models.py ./models --only theta-3B --download
python recognize.py --fixture BCDA --theta ./models/theta-3B
mkdir subset
cp results/heads.npz results/digests.json subset/
python src/encode.py ./models/theta-3B --results subset --cache subset/cache --limit 2
```

The recognition command runs a fresh Theta query against the recorded
reference bank. The first two subset encodings cover the original output rows and the learned
head. This deliberately leaves `complete` false in `subset/theta.json`.
Remove the limit to process every head. Use a separate empty cache if you
change the model, preprocessing, code or numerical settings.

### Optional external validation

The Bitext data are **not bundled**. Read the
[dataset card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/blob/430d1a89bd93bd1fa23c16f29dd53e73f0087443/README.md)
and [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Obtain the pinned
[original CSV](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv)
as `bitext.csv`. The code checks the SHA-256 before taking either sample.

```bash
python reproduce.py --out verified --full --models ./models --bitext ./bitext.csv
python proofs/replay.py verified --full --bitext
```

The first evaluation uses 432 instructions. The second takes 864 different
instructions across the same 27 intents. The first set motivated an additional
independent encoder in the second. Neither supplied labels or features for
training. See `results/external.json` and `results/extra-holdout.json`.

## Test a service that shares four scores

The score-sharing study is separate from the hard-answer experiment.
It needs the two replay dependencies for loopback HTTPS. For the
in-memory version, NumPy is sufficient. Start in the repository root.

```bash
python src/cooperative.py --out runs/scores
python src/cooperative.py --out runs/scores-memory --memory
```

The local fixture intentionally returns four recorded FP32 scores per
training request. Each learner gets the same registered hidden features.
One uses all four numbers, another keeps only the winning label, and a
third doubles the centered scores. This follow-up uses an unregularized
minimum-norm fit and the original feature magnitudes. See
[the proof](PROOFS.md#what-cooperation-changes) and
[the measured comparisons](results/cooperative.json). Use a new output
directory for each run. This independent experiment has its own entry
point outside `reproduce.py`.

With the full requirements and a local verified Theta folder, this
additional command encodes the complete new 4 × 2,048 readout and
decodes it against a blank template, then evaluates the reconstruction.

```bash
python src/cooperative.py --out runs/scores-theta --theta ./models/theta-3B
```

## Verify the finite-data obstruction

Use `python proofs/subspace.py` with NumPy alone. This verifies an integer
determinant and the exact decisions of two known readouts on all 704
training and test rows. It leaves the published files untouched. To create
a new example, run `python proofs/subspace.py --write-to runs/new-witness`.
You can pass `--data rerun/data` for a replay of the same fixture.
For a browser check, open **Reply prediction**, expand **Can identical training replies hide completely different decisions?**, then choose **Verify the proof**. The proof uses the numerical features and native weights, including test features. It is separate from the predictors. See
[the scope and derivation](PROOFS.md#an-exact-obstruction-on-the-measured-smollm3-features).

## Compare a new run with the release

Use the [replay checker](proofs/replay.py) with the path of your new run
and its scope flags. An ordinary cached run compares 38 files. Adding
`--compile --whole` compares 62. A full run compares 71, or 73 with both
Bitext samples. Add `--memory` for an in-process rerun. Add `--json` to
print a machine-readable record containing each observed digest. A missing
or changed selected file produces a nonzero exit code.

The comparator checks all ordered training histories in the whole-model
run. It hashes array names, data types, shapes and exact bytes independently
of NPZ compression. It compares JSON after removing timing and cache-work
fields listed in the checker. It retains transport fields unless you pass
`--memory`. Other selected files use all their bytes. The output covers
the named experiment, excluding extra unselected files and separate studies
such as the operator-provided scores.

This is a stringent test of repeatability on a matching numerical stack.
Small differences in kernels can change results on other machines. Inspect
differences against the original arrays and test decisions directly. Treat
a skipped comparison as missing evidence. A match alone cannot distinguish
an independently recomputed file from a copied one. The cached path reuses
the public model outputs and the expensive Theta measurements by design.

## Read the results

- [METHODS.md](METHODS.md) defines the evidence boundaries, algorithms,
  sampling, file formats and limitations.
- [PLAN.md](PLAN.md) is the primary experiment plan. The
  [addendum](WHOLE-MODEL-PLAN.md) records follow-up experiments. Neither is
  a public preregistration.
- [SOURCES.md](SOURCES.md) gives the research and implementation sources.
  [NOTICE.md](NOTICE.md) lists third-party code and data provenance.
- [FILES.md](FILES.md) maps questions to executable programs and result files.
- `SHA256SUMS` covers the distributed files except itself. From this
  directory run `sha256sum -c SHA256SUMS`. This detects file changes against
  the bundled list. Trust in that list must come from outside the archive.

## Compare the reusable receiver with the study

Run from the repository root after installing the replay dependencies.
Use a fresh directory for each invocation. The second command also needs
the CPU compiler setup above.

```bash
python scripts/bridge.py --out runs/numpy
python scripts/bridge.py --out runs/inductor --backend inductor
```

The bridge sends the same 512 registered training requests in the first
study order through the loopback fixture. A callback pairs each admitted
hard label with its registered feature vector and updates the generic
receiver. Evaluation uses 192 different requests at seven prefix sizes.
The shipped measurements are in `results/bridge-numpy.json` and
`results/bridge-inductor.json`. Both scored the same 1,344 choices as the
batch solution, with identical FP32 matrices at every saved prefix. The
script reports differences and exits with an error if either comparison
fails. The compact three-event check is a useful starting point when
numerical results change across machines.

### Predict queues using only local text features

This additional packaging check uses the same split and order with a
fixed 1,024-dimensional text feature map. Both programs see approved
request strings and observed queue codes alone. The reference publisher
solves the batch ridge problem. A separate receiver consumes each joined
pair over TLS and compares its record to the target before the next pair.

```bash
python scripts/text_replay.py --out runs/local-text
python scripts/text_replay.py --out runs/compiled-text --backend inductor
```

Both CPU runs reached the same record at event 512 and agreed on all 192
predictions. They matched 109 of 192 service decisions. The simple fixed-D
baseline matched 86. The training-vocabulary character model in the
original study matched 128. All three use the same held-out requests.
This extra check was developed after the study. The map is a convenient
way to use the package without downloading an encoder. See
[the input contract](docs/STREAMS.md) for limitations.

## Build the paper and browser demo

From a clean checkout the presentation builds read the measured files in
`data/` and `results/`. They leave the checked-in report alone. The
published data include small transformer snapshots in `data/replay/`.
The HTML build embeds all inference data locally, including the two
small models and the precomputed weight descriptors. It does not bundle
the full Theta checkpoint or execute Theta in JavaScript.

```bash
python -m pip install numpy==2.3.5 safetensors==0.8.0
python browser/build.py
python browser/verify.py --quick
python browser/verify.py
```

Open `build/weight-study.html` in a browser supporting Web Crypto and
modern JavaScript. If local files cannot use Web Crypto on your system,
serve the build directory locally using
`python -m http.server --bind 127.0.0.1 --directory build 9000` and visit
`http://127.0.0.1:9000/weight-study.html`. The verification commands need
Node 22 or later. The browser comparison examines rounding against the
pinned PyTorch run. One of 12,884 byte winners differed in the initial
Theta reconstruction. The release itself agreed on all 12,884.

The PDF build uses ReportLab and the Open Sans, Noto Serif and DejaVu
Sans Mono fonts at the Linux paths in `reports/report_base.py`. The
corresponding Debian packages are `fonts-open-sans`, `fonts-noto-core`
and `fonts-dejavu-core`. Other systems need equivalent font locations.
The original PDF is already in `reports/`.

```bash
python -m pip install reportlab==4.4.9
python reports/build.py
```

The output is `build/traffic-and-model-weights.pdf`. The sources are
defined in `reports/refs.py`. Running that file directly regenerates
`SOURCES.md`. Diagrams and tables use the stored measurements, so new
experiments with different outcomes require an editorial review of the
narrative and figure scales. The report builder checks its page geometry.

## Build on an exact hit

This is the shortest end-to-end test with a real compiler. Prepare the
[CPU environment](#compile-the-complete-language-models) first. The
four invocations use separate output directories.

```bash
python scripts/on_match.py --task queue --out runs/queue-hit
python scripts/on_match.py --task queue --control --out runs/queue-miss
python scripts/on_match.py --task subject --out runs/subject-hit
python scripts/on_match.py --task subject --control --out runs/subject-miss
```

Each invocation uses a fresh training process with a local HTTPS fixture.
Its 512 training responses are previously measured SmolLM3 outputs.
No external service is queried. The observer checks the initial state
and each optimizer update against a registered digest. The training
process never reads a target tensor file. On a match it saves the live
parameters and pauses training while a separate process validates their
digest, builds the native package and runs **fresh** inference for 192
held-out requests. The worker uses only those saved parameters as the
weight source. Executable code and the graph come from the local repository.
Later training continues from the parent’s original optimizer and weights.

To include a fresh Theta-3B pass in that callback, install the full
requirements after CPU PyTorch. Download only the pinned Theta release
if it is missing locally. The download is about 14.82 GB and the procedure
checks all six files before loading. Each complete small model fits one
padded window. The two optional commands run the measurement separately.

```bash
python -m pip install -r requirements.txt
python models.py ./models --only theta-3B --download
python scripts/on_match.py --task queue --theta ./models/theta-3B --out runs/queue-weight-space
python scripts/on_match.py --task subject --theta ./models/theta-3B --out runs/subject-weight-space
```

For each hit, `hit-STEP/matched.safetensors` is the fresh snapshot and
`hit-STEP/native/` contains the native build. With `--theta` the run also
writes `hit-STEP/descriptor.npz`. The worker compares 1,548 ordered
128-dimensional tokens to the recorded reference. It reports the cosine,
maximum absolute error and whether the FP32 token fingerprints agree.
No similarity cutoff can produce a build. A missing or invalid requested
encoder stops a matched run. A miss triggers neither worker.

| Task and condition | States checked | Hit | Native replies |
|---|---:|---:|---:|
| Queue, registered recipe | 145 | 128 | 192 |
| Queue, seed incremented | 145 | None | 0 |
| Subject, registered recipe | 193 | 192 | 192 |
| Subject, one training byte altered | 193 | None | 0 |

The top-level `trajectory.json` contains every observed digest, and
`summary.json` contains hits, builds and comparisons. Only after the run
does the driver compare the trajectory with the bundled reference history.
The measured outcomes above depend on the pinned numerical environment.
If a different host misses the target, keep that result. The live build
will not fall back to the distributed snapshot.

The working directories contain native executables and should stay private.
Use the probe command below with the build folder for that hit and the
digest printed by your build. See [recorded summaries](results/on-match.json).
The native package hashes distinguish individual compilations. Exact model
identity is evaluated on the canonical source tensors.

## Compile the complete language models

The following build uses the **actual received inference weights** in
`data/replay/`. It recompiles one full small transformer at a time into
an AOTInductor CPU package, reloads the result and runs the model in a
local HTTPS handler. The handler checks the registered request and then
calls the new package inside the HTTP request. This step performs fresh
inference for all 192 held-out requests per task. Only after the last reply
does the evaluator read the stored predictions and SmolLM3 labels.

Tested on Linux x86-64 with Python 3.12, a C++ compiler, CPU PyTorch 2.9.1,
NumPy 2.3.5, safetensors 0.8.0 and cryptography 50.0.0. In a fresh environment
at the repository root, run the commands below.

```bash
python -m pip install -r requirements-replay.txt safetensors==0.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python scripts/compile_model.py --task queue --out runs/queue
python scripts/compile_model.py --task subject --out runs/subject
```

Use `make native` to run both commands in automatically selected fresh
build directories. If you have just run `reproduce.py --out rerun --whole`,
you can add `--rerun rerun` to either Python command to compile the new
receiver state. The script compares all named and shaped inference
parameters through the registered digest and stops on a mismatch.

The output directory contains a readable `model.aten.txt`, the local
executable `receiver.pt2` and `summary.json`. The fixed input is one
128-position int64 sequence. The output contains all 256 logits at each
position. The routing task selects the largest A–D score after a line feed.
The subject task uses full-vocabulary greedy decoding for up to 12 bytes.
The 192 registered subject prefixes can be transported as UTF-8, including
empty responses. An invalid UTF-8 prefix would be rejected by this fixture.

**Trust the build source.** A native `.pt2` package contains executable
code. Keep it in a private directory. Load only artifacts you built and
verified. The machine-specific binary is deliberately excluded from Git.
Its checksum can change across builds. The command prints the SHA-256 of
the new executable. Use that exact trusted value for a subsequent local
probe in the same environment.

```bash
python scripts/probe_native.py --build runs/queue --expected YOUR_BUILD_SHA256 --prompt "Where is my order"
```

The script checks the provided build digest before calling the native loader.
A digest from an untrusted archive is unsafe. The field `tensor_sha256`
identifies the source inference parameters under the study convention.
The separate `package_sha256` identifies one generated executable.

| Native CPU package | Agreement with the local receiver | Agreement with SmolLM3 |
|---|---:|---:|
| [Queue](results/aot-queue.json) | 192/192 codes | 72/192 codes |
| [Subject](results/aot-subject.json) | 192/192 prefixes | 0/192 prefixes |

These counts measure the stated decision rules on a fixed test set.
Native and eager floating-point logits need not be bit-identical. Both
result files include a per-request record and the maximum absolute
logit difference for one fixed smoke-test input. For an independent
causal implementation, `python proofs/forward.py` uses NumPy alone.
