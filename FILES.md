# Guide to the lab

Start with [the local file checker](docs/DOWNLOADS.md) and [the partial-transfer research](progressive/README.md) for the new download work. This guide covers the original lab.

Read the [report](reports/traffic-and-model-weights.pdf) for the results and
[README](README.md) for setup. Build the standalone HTML with `make web`.
It needs no Python installation to view. [METHODS](METHODS.md) defines the measures.
The studies use decimal file sizes and binary memory units where indicated.

## Reusable code

| Task | Source |
|---|---|
| Validate schema, join pairs, update and save | `traffic_weights/core.py` |
| Encode request text with a fixed vocabulary-free map | `traffic_weights/text.py`, `scripts/text_replay.py` and `results/text-replay-*.json` |
| Compile the numerical step | `traffic_weights/inductor.py` |
| Check a local Theta release and embed the readout | `traffic_weights/theta.py` and `traffic_weights/theta-*.json` |
| Check equality, cosine and decisions | `traffic_weights/compare.py` |
| Compile, predict, embed or compare from the shell | `traffic_weights/cli.py` and [stream guide](docs/STREAMS.md) |
| Build a portable Python archive | `scripts/build.py` and `scripts/example.py` |
| Compare with measured batch fits | `scripts/bridge.py` and `results/bridge-*.json` |
| Verify the 707-row rank certificate and alternate decisions | `proofs/subspace.py`, `results/subspace.json`, `results/subspace.npz` |
| Check exact examples, claims and file integrity | `proofs/exact.py`, `proofs/verify.py` and `scripts/checksums.py` |
| Compare a separate experiment to the published records | [Replay checker](proofs/replay.py) and [scope flags](REPRODUCE.md#compare-a-new-run-with-the-release) |
| Trigger a fresh build from a matching training step | `scripts/on_match.py`, `scripts/check_embedding.py`, `results/on-match.json` |
| Build an executable receiver and test live HTTPS predictions | `scripts/compile_model.py`, `scripts/probe_native.py`, `results/aot-*.json`, `results/aot-*.aten.txt` |
| Execute the verified local weights in pure NumPy | `proofs/forward.py`, `results/numpy-forward.json` |
| Build the demo and research paper | `browser/build.py` and `reports/build.py` |

## Follow a request

| Stage | Programs | Main evidence |
|---|---|---|
| Define the synthetic population | `src/messages.py` | `data/messages.jsonl` has IDs, text, intent, template, partition and author labels. |
| Label the queue tickets | `src/backbone.py` | `data/model.json`, `features.npz`, `teacher.npz` record the prompt, hidden vectors and separate projection evidence. The alternate prompt has its own `data/alternate/` directory. |
| Run independent text models | `src/independent.py`, `src/qwen.py` | `data/independent.*` and `data/qwen.*` pair features with IDs and metadata. |
| Validate and lower HTTP | `src/traffic.py` | `data/base.jsonl`, `rotate.jsonl`, `transport.json` contain typed events and length controls. The first two are service fixtures. Only the training partition supplies fitting labels. |
| Build the readouts | `src/fit.py`, `demo.py` | `results/heads.npz`, `digests.json` and `independent_heads.npz` distinguish local, independent and native matrices. |
| Compile the numerical programs | `src/compiled.py`, `src/fullgraph.py` | `results/compiled.json`, `fullgraph.json` and the exported `*.aten.txt` operator graphs. |
| Measure decision agreement | `src/evaluate.py`, `src/uncertainty.py` | `behavior.json`, `decisions.npz`, `sensitivity.json`, `shuffle.json`, `sets.npz`, `uncertainty.json`. |
| Score new distributions | `src/external.py`, `src/shift.py` | `external.json`, `extra-holdout.json`, `shift.json`, `independent-qwen.npz`. Original Bitext prompts are excluded. |
| Compare weight states | `src/encode.py`, `src/space.py`, `src/text_space.py` | `theta.json`, `latents.npz`, `decoded.npz`, `space.json`, `text-theta.*`, `text-space.json`. |
| Test an operator-approved four-score stream | `src/cooperative.py` | `cooperative.json`, `cooperative.npz` and `cooperative-theta.npz` cover interpolation, controls and the reconstruction. |
| Infer a rule within a catalog | `recognize.py`, `src/catalog.py` | `space.json` has cosine rankings. `paired-catalog.json` adds the stronger paired-answer experiment and all 256 trial offsets. |
| Detect changes | `monitor.py`, `src/forecast.py`, `src/alarm.py`, `src/stratified.py`, `src/prompt_test.py` | `forecast*.json`, `alarm.json`, `stratified.json`, `prompt.json`, `alternate_*.npz`. |

## Follow a complete model

| Question | Programs | Main evidence in results |
|---|---|---|
| Did the small release actually form? | `src/build_byte.py`, `src/byte_model.py`, `src/observe.py`, `watch.py` | `byte-release.json`, `byte-target.safetensors`, `byte-observed.json` with both complete hash histories. |
| How did its behavior change? | `src/byte_space.py` | `byte-theta.json`, `byte-latents.npz`, `byte-decoded.safetensors`, `byte-space.json`, `byte-decisions.npz`. |
| Does fitting the latent help? | `src/refine.py` | `byte-refined.safetensors`, `byte-refined-code.npz`, `refine-trace.json`, `refine.json`, `refine-decisions.npz`. |
| Does the result extend to free text? | `src/generate_subjects.py`, `src/subjects.py`, `src/writing_audit.py` | `data/subjects.jsonl` and `data/subject-model.json` are the source. In `results/`, use `subject-release.json`, `subject-observed.json`, `subject-*.safetensors`, `subject-theta.json`, `subject-latents.npz`, `subject-evaluation.json`, `subject-rollouts.json`, `subject-predictions.npz` and `subject-audit.json`. |
| Does an actual checkpoint arrive and load? | `models.py`, `src/release.py`, `src/transfer.py`, `src/binding.py` | `data/releases.json`, `data/layouts.json`, `data/qwen-release.json` hold pins. `results/receipts.json`, `transfer.json` and `binding-*.json` distinguish receipt, artifact controls and cooperative execution. |

## Reading the arrays

Load only numerical or string arrays with `numpy.load(path, allow_pickle=False)`.
The order of messages and the feature bank's `rid` vector must match.
`heads.npz` stores one FP32 matrix for each named state. Identical aliases
share a SHA-256 in `digests.json`. The aligned Theta records use the same keys.

- `native_ABCD` holds four actual output rows from the service.
- `fit_ABCD` is the local head fit on 512 examples. `ref_ABCD` uses 128 separate examples.
- `BCDA` advances every code. `BACD` swaps the first two.
- `s0_64_ABCD` means order 0 after 64 original pairs. `s0_64_null` is a label shuffle.
- `change_recent_320` uses the latest 64 pairs at request 320. `change_all_320` uses all 320.
- `base_128` in the small-model records is update 128, independent of the readout names.

## Browser and reruns

`browser/engine.js` evaluates the small models. `browser/receiver.js` contains
the independent browser solver and catalog search. The separate checker in
`browser/certificate.js` reproduces the integer proof and reads the two
weight matrices held outside the learning code. `browser/stream_data.py`
packages the original feature bits. `browser/pack.py` emits the canonical
records from measured Python checkpoints in `data/replay`. New states can be found in
`rerun/.cache/bytes` after a whole-model rerun. `browser/verify.py` and
`browser/review.cjs` compare the HTML data and arithmetic with the stored
Python measurements in `browser*.json`. All required inference weights
for the interactive exercises are embedded during the build.

`reproduce.py` creates an isolated copy of the programs, with its own
`data/`, `results/` and ephemeral `.cache/`. Example outputs shown in the
report correspond to the bundled archive. The unit tests in `tests/` check
the implementation and the original evidence. The SHA-256 file list covers
all distributed files except itself. See [NOTICE](NOTICE.md) for provenance
and [SOURCES](SOURCES.md) for references.
