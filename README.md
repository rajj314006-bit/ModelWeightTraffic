# ModelWeightTraffic

**How much can you learn about an AI model before its download finishes?**

This project tests four ways to answer that question. A local checker
recognizes weight files across sites. A neural predictor estimates a narrow
language metric from the beginning of an ordinary file. A cooperating publisher
can send a rough version of every layer first so the recipient can run it.
A client can also request selected parts of an ordinary file to run an
[exact, fixed test](progressive/RANGES.md) before fetching the remaining weights.

[Interactive evidence](reports/download-lab.html) ·
[Download checker and Windows guide](docs/DOWNLOADS.md) ·
[Experiments and results](progressive/README.md) ·
[Mathematical limits](progressive/WIRE.md) ·
[MIT license](LICENSE)

### Explore without installing anything

Download [the standalone HTML file](reports/download-lab.html) using GitHub’s
**Download raw file** button, then open the saved file in a browser. Change
the byte budget, inspect any of 192 test decisions, replay a changed file,
or compare predictions against the original measurements. It uses embedded
data and runs offline.

## Try the local checker

Use Python 3.11 or later from the repository root. On Windows, `py` can
replace `python`. The two commands below use a bundled test file.

```bash
python -m pip install .
python -m traffic_weights.guard check data/replay/base_128.safetensors
```

A complete match reports `byte_match`. To watch a folder you control, run
`python -m traffic_weights.guard watch PATH_TO_FOLDER` and start a new
download there. Use Ctrl+C to stop. The observer reads ordinary application
bytes **after** the client decrypts them. It never sees URLs or sends a
report. It does not inspect other devices, install a root certificate,
or block downloads. Unknown models remain available.

| Question | Measured evidence | Limit |
| --- | --- | --- |
| Can a client recognize a file before completion? | [Three live public transfers](progressive/evidence/downloads.json) from GitHub and Hugging Face produced candidates after 32,792 to 41,264 bytes. | A changed last bit still produced the same candidate. Only the complete hash detected the difference. |
| Can an ordinary prefix predict behavior? | On 96 related Pythia checkpoints a small neural model estimated language loss with [0.190 bits/byte mean absolute error](progressive/README.md) versus 0.555 for a training mean. | A simpler linear model did better on the late-only comparison. There are only four training trajectories. |
| Can I run an exact test on an ordinary file? | On four Pythia releases, [selected HTTP ranges](progressive/RANGES.md) reproduced all 10,976 next-token choices after 70–84% of each file. | Known layout, trusted range digests and fixed input texts. The separate four-choice test always returned A. |
| Can any early decisions be proved? | Given complete hidden states, [112 of 192](progressive/evidence/projection.json) four-choice decisions were certain using 8,448 of 16,384 raw readout bytes. | This bound covers the final projection alone. A whole-model preview has different hidden states. |

A [privacy experiment](progressive/PRIVACY.md) tested one delivery order for
everyone. It certified 95% of a fixed readout's decisions by 11,888 bytes
without asking the server for input-specific blocks.

The download checker compares local file fingerprints. The statistical
experiments are separate commands. A user can [verify independent signed
reviews](docs/DOWNLOADS.md#independent-signed-evaluations) and decide what
evidence to trust. File identity alone says nothing about safety.

## Original study · Traffic Weight Lab

Can an application recognize the moment a local model reaches a known
weight set, then use that model to predict the next reply?

This repository builds a **receiver for approved request–response events**.
You choose the features, labels and target. It compiles valid events into
updates, checks every resulting state, saves the first matching model and
runs probes immediately. A small example runs on a laptop with Python and
NumPy. The research lab adds loopback HTTPS, PyTorch Inductor, two complete
byte-level language models and real [Theta-3B](https://weightspacelabs.ai/theta/)
weight embeddings.

[Findings in plain English](FINDINGS.md) · [Proofs](PROOFS.md) · [Research paper](reports/traffic-and-model-weights.pdf) ·
[Stream format](docs/STREAMS.md) · [Reproduction](REPRODUCE.md) ·
[Sources](SOURCES.md) · [File map](FILES.md)

```text
Your client or test service
    └─ completed request + final reply, joined by ID after TLS
         └─ validate → typed example → fixed update program → local weights
                                                        ├─ exact target check
                                                        ├─ optional Theta encoding
                                                        └─ probe predictions
```

**The boundary matters.** Ordinary replies generally admit many possible
weight sets. A hit establishes a fact about the local state under the
declared recipe. Service behavior still needs its own test. The lab uses
simulated exchanges and public checkpoints. It has no packet capture,
transparent proxy, or third-party inference target.

## Try it in a minute

Use Python 3.11 or later from the extracted repository root. These examples
use a POSIX shell. On Windows activate with `.venv\Scripts\Activate.ps1`
in PowerShell. The research environment used Python 3.12 on Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -I proofs/exact.py
python -m traffic_weights compile --schema examples/three-events/schema.json --events examples/three-events/events.jsonl --probes examples/three-events/probes.jsonl --target-file examples/three-events/target.json --out runs/first
```

Choose a new output directory for each run. The example checks four states,
including initialization. **Event 2 hits the target.** The held-out probe
returns `dispatch` at that step. Event 3 changes the answer to `assist`.
The two matrices have cosine similarity 0.989949.

```bash
python -m traffic_weights compare --left runs/first/matched.twhead --right runs/first/final.twhead --probes examples/three-events/probes.jsonl
```

The compilation command writes a per-step `trajectory.jsonl`, a `summary.json` and a
`final.twhead`. With a hit, `matched.twhead` preserves the first match even
when later updates move away. Omit `--target-file` to train without asserting
identity. Start with the [three events](examples/three-events/events.jsonl)
and [the hand calculation](PROOFS.md#a-complete-hand-calculation).

To run both recovered **language models** on a fresh synthetic request,
use the same NumPy-only environment. This command verifies the received
tensors before executing a separate implementation of causal attention.

```bash
python proofs/forward.py --prompt "Where is my order"
```

The tiny routing model chooses D (returns) here. The wrong answer is
informative. An exact replay preserves a weak model's mistakes too.

## Build and verify

With GNU Make, `make demo` builds the portable CLI and runs the example in
a fresh folder. All the following targets use the weights already supplied with the source.

| Command | Result |
|---|---|
| `make build` | Creates `dist/traffic-weights.pyz`. Run it with `python dist/traffic-weights.pyz --help`. NumPy stays external. |
| `make wheel` | Builds an installable Python wheel in `dist/`. |
| `make verify` | Checks file hashes, mathematical witnesses, measured arrays, receiver tests and the portable CLI. Use an unmodified release for the checksum step. |
| `make web` | Builds `build/weight-study.html`, a standalone browser demo. Also install `safetensors`. |
| `make compile` | Exports the update graph and compiles it with PyTorch Inductor. Requires CPU PyTorch and a C++ toolchain. |
| `make native` | Builds two complete CPU `.pt2` packages and tests 384 live loopback HTTPS requests. See [native builds](REPRODUCE.md#compile-the-complete-language-models). |
| `make report` | Typesets the paper in `build/`. See [dependencies](REPRODUCE.md#build-the-paper-and-browser-demo). |

Without Make, use `python scripts/build.py`, `python scripts/example.py`,
`python proofs/verify.py`, `python proofs/forward.py` and `python -m unittest discover -s tests -p test_receiver.py -v`.
To compile the tensor program on Linux, install CPU PyTorch and use the
Inductor backend.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python scripts/build.py
python scripts/example.py --backend inductor
```

To compile and exercise both **complete receiver models**, also install
the two dependencies below. These commands build local native artifacts.
The synthetic service computes a fresh reply for every HTTPS request.

```bash
python -m pip install cryptography==50.0.0 safetensors==0.8.0
python scripts/compile_model.py --task queue --out runs/queue
python scripts/compile_model.py --task subject --out runs/subject
```

## Compile when the target forms

With the same CPU dependencies, run the entire experiment in one command.
The first command below starts a fresh local learner. The second is its
negative control. Start in the repository root and use new output paths.

```bash
python scripts/on_match.py --task queue --out runs/live
python scripts/on_match.py --task queue --control --out runs/control
```

The receiver admits 512 synthetic HTTPS exchanges, trains in batches of 32
and checks every update. The first pass uses incoming pairs. Later passes
reuse the admitted events. In the measured run, the digest matched at
update 128. The callback saved **the newly formed state**, compiled it,
served 192 new requests over loopback and then resumed training. At update
129 the weights had already changed. The different seed produced no build.

Use `--task subject` to learn from full-text replies. Its control changes
one byte of a training response. Add `--theta ./models/theta-3B` to either
task to run the real weight encoder on every hit. This option needs the
[separate model setup](REPRODUCE.md#build-on-an-exact-hit).
The full tensor digest determines the hit. The optional descriptor is an
additional measurement. [Inspect all four runs](results/on-match.json).

## Use your own events

Keep the receiver at an application boundary you control. Fix one feature
extractor version and an ordered list of classes. The general receiver
fits a regularized linear classifier. It accepts request text or numerical
features and one observed class per completed response. The separate free-text learner is
in [the research lab](REPRODUCE.md).

```python
from traffic_weights import Receiver, Schema, paired_event

schema = Schema("helpdesk-features-v1", 2, ("assist", "dispatch"), ridge=1.0)
receiver = Receiver(schema)
request = {"id": "t-001", "features": [1.0, 0.0]}
reply = {"id": "t-001", "answer": "assist"}
state = receiver.admit(paired_event(request, reply))
print(state.sha256, state.predict([4, 5])["label"])
```

To start with text alone, use [these nine labeled requests](examples/text-queue/events.jsonl).
The built-in feature map requires no pretrained model. This example reads
one record at a time from standard input. It reports the target hit at
event 6 on standard error before the final summary on standard output.

```bash
python -m traffic_weights compile --schema examples/text-queue/schema.json --events - --probes examples/text-queue/probes.jsonl --target-file examples/text-queue/target.json --emit-hits --out runs/text < examples/text-queue/events.jsonl
python -m traffic_weights shapes --classes 3
```

The [stream guide](docs/STREAMS.md) describes correlation, input bounds,
privacy, target registration, the model file and the optional Theta adapter.
The [bridge](scripts/bridge.py) replays all 512 training pairs over local
TLS and compares each implementation to seven independent batch fits.

## What can the replies identify?

**The original service readout cannot form under the specified ridge
recipe in exact arithmetic.** Its score differences extend outside the
span of the 512 training feature vectors. A different readout still
predicted 182 of 192 service replies using those privileged features.

The [proof](PROOFS.md#an-exact-obstruction-on-the-measured-smollm3-features)
checks a 707 × 707 determinant using integers. It also supplies a fixed
counterexample that agrees with all 512 training answers and disagrees on
all 192 test requests. This construction deliberately uses the test
features and native weights to demonstrate ambiguity. It is excluded
from prediction benchmarks.

```bash
python proofs/subspace.py
```

For an interactive check, run `make web`, open `build/weight-study.html`
and select **Reply prediction**. Expand the question about identical
training replies and click **Verify the proof**. The browser recomputes
the determinant and all 704 pairs of decisions. Switch between training
and new tickets to see where the two models disagree.

## What happened in the experiments?

![Weight identity, next-byte agreement and routing fidelity at five observed updates](docs/formation.svg)

| Question | Measured result | Inspect |
|---|---|---|
| Can a complete model form? | All 247,680 inference parameters matched the known local byte transformer at update 128. A different initialization missed it. | [Trajectory](results/byte-observed.json) |
| Does this mean it behaves like the 3B service? | The exact local model matched 72 of 192 SmolLM3 queue choices. | [Behavior](results/byte-space.json) |
| How far do words and hard labels get by themselves? | The built-in text features predicted 109/192 queue choices. Always choosing D predicted 86/192. | [Local text replay](results/text-replay-numpy.json) |
| How well can a new readout predict replies? | Shared SmolLM3 features gave 182/192. A separate Qwen3 text embedding gave 156/192. On an external 864-example sample those became 781 and 535. | [Held out](results/shift.json) · [External](results/extra-holdout.json) |
| What if the operator shares every routing score? | A separate experiment with shared hidden features and four scores matched 191/192. Its winner-only control under the same fitting rule matched 170/192. | [Cooperative experiment](results/cooperative.json) |
| Can a close embedding hide a different decision? | Rotating four output codes gave pooled Theta cosine 0.987938 and **0/192** identical choices. | [Pairs](results/space.json) |
| Does token order help identify a known rule? | Ordered Theta found 24/24 mappings against a separate reference bank. The mean found 1/24. Raw weights also found 24/24. | [Catalog](results/space.json) |
| What happens with generated text? | A second small model formed at update 192. It matched 192/192 local release prefixes and 0/192 SmolLM3 prefixes in the first 12 bytes of independent generation. | [Text results](results/subject-evaluation.json) |

The 24 mappings permute the same four labels. They are dependent variants.
The shared-feature experiment has privileged access to the service
representation. Theta encodes **weights**. The experiment runs it on both
complete small models and selected readouts of the larger systems.
It does not recover a remote 3B checkpoint.

## Run the research lab

```bash
python -m pip install -r requirements-replay.txt
python demo.py --events 512 --https
python demo.py --basis qwen --https
python src/cooperative.py --out runs/scores
python recognize.py --fixture BCDA
python monitor.py --change swap
```

These commands use bundled public or synthetic records. The HTTPS fixture
binds to loopback. The quick run reuses measured 3B outputs. For the
full training procedure, download pins, hardware needs, negative controls
and the external evaluation, see [REPRODUCE.md](REPRODUCE.md). The four
optional pretrained snapshots total about 22.3 GB. The repository excludes
their full weights and the external Bitext records.

## License and publication

Original code is under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md)
for third-party licenses and model provenance. Keep those notices with
redistributions. See [contributing and publication](CONTRIBUTING.md) for
a clean local release and GitHub setup.
