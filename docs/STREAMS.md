# Bringing an approved stream to the receiver

The package observes **completed application exchanges** from a client,
service or test harness under your control. The public entry point is
`Receiver.admit(record)`. Its input is data. Only the fixed numerical
update is compiled. You can use the package in a worker without running
a web server.

The included HTTPS simulation is a separate adapter. It replays synthetic
requests through a localhost server and observes the client's complete
response after TLS. It never reads other traffic. See [traffic.py](../src/traffic.py)
and [the bridge](../scripts/bridge.py). Use `--memory` on the bridge to
exercise the event path without networking.

## Define the prediction question

For example, predict which queue a help desk will select. Choose a fixed,
versioned map from a **request available before the response** to a feature
vector. The response supplies one label. Avoid fields that reveal the answer
or would be absent when a new prediction is needed. Hold out whole users,
topics or time periods when ordinary row splitting could leak information.

The receiver handles any declared class set of size 2 through 256 and
feature dimension 1 through 4,096. To model a continuous target, a new
tokenizer or an open-ended response, change the update rule and validation
criteria. See [the free-text experiment](../METHODS.md#12-free-text-behavior)
for one concrete byte-level option.

## When the only input is text

The optional fixed feature map uses the schema ID
`ascii-fold-word-byte345-blake2b-v1`. In CLI input, use `text` in place of
`features` for this reserved schema. Keep `id` and the `answer` class as
usual. Example records are in [text-queue](../examples/text-queue/events.jsonl).
A probe has only `id` and `text`. Each text must be 1–4,096 UTF-8 bytes.
Strings with no usable features are rejected.

```bash
python -m traffic_weights compile --schema examples/text-queue/schema.json --events - --probes examples/text-queue/probes.jsonl --target-file examples/text-queue/target.json --emit-hits --out runs/text < examples/text-queue/events.jsonl
```

Use `--events -` for any bounded JSON Lines stream on standard input.
The optional `--emit-hits` flag prints a JSON record to standard error
on every target match before reading the next event. The final summary
goes to standard output after end of input. An immediate hit refers only
to the valid prefix at that moment. A later bad event still fails the
whole file transaction. Avoid irreversible actions based on a provisional hit.

The Python API keeps the text transform explicit.

```python
from traffic_weights import Receiver, text_record, text_schema

schema = text_schema(["billing", "delivery", "returns"])
learner = Receiver(schema)
pair = {"id": "r1", "text": "Please check this invoice.", "answer": "billing"}
state = learner.admit(text_record(schema, pair))
probe = text_record(schema, {"id": "p1", "text": "Invoice question"}, probe=True)
print(state.predict(probe["features"]))
```

The transform folds ASCII capitals. It splits UTF-8 bytes into runs of
ASCII letters, digits and bytes above 127. It counts a word with weight
two and its space-padded 3–5 byte substrings with weight one. An eight-byte
BLAKE2b digest with personalization `traffic-text-v1` assigns a bin
from its first seven little-endian bytes and a sign from the low bit of
the final byte. Hash collisions are possible. This is a surface-text
baseline with no learned vocabulary and no anonymity guarantee. Use
separate held-out examples when judging its utility for your language.

## File contract

A schema is a single UTF-8 JSON object, up to 64 KiB. All fields are
required in a schema file.

```json
{
  "feature_space": "desk-example-v1",
  "dimension": 2,
  "labels": ["assist", "dispatch"],
  "ridge": 1.0
}
```

`feature_space` should change whenever preprocessing, representation,
tokenizer, upstream model, pooling, label semantics or prompt context
changes. Keep its full specification elsewhere under version control. This
identifier is an assertion by the caller. The receiver cannot detect a
different feature extractor that emits the same shape.

Use UTF-8 JSON Lines for joined pairs. Each nonempty line is one object.
Empty lines, duplicate keys and unexpected fields are rejected. The maximum
is 512 KiB per record including its line ending. Avoid byte-order marks.

```json
{"id":"sample-1","features":[1,0],"answer":"assist"}
{"id":"sample-2","features":[0,1],"answer":"dispatch"}
{"id":"sample-3","features":[1,0],"answer":"assist"}
```

A probe omits the answer. Probe and training IDs must be disjoint.

```json
{"id":"new-ticket","features":[4,5]}
```

| Field | Validation |
|---|---|
| `id`, `feature_space` and labels | 1–96 ASCII letters, digits, dots, underscores or hyphens. The first character must be a letter or digit. |
| `features` | An array of exactly `dimension` numbers. A finite, nonzero FP64 norm must be representable. Magnitude is discarded by unit normalization. |
| `answer` | One of the unique, ordered labels. Ties at inference select the earliest label. |
| `ridge` | Positive coefficient from 1e-12 to 1e12. Begin with a moderate value and check numerical stability on your data. |

Keep the input source ordered. The receiver rejects repeated IDs within
an instance. Decide upstream how to join concurrent requests, handle retries
and reject incomplete, cancelled or still-streaming responses. Invalid
events leave the current state unchanged. If a file run fails before it
is committed, its partial results are discarded. Use a private output
directory that other processes cannot modify. A complete input containing
only a valid prefix looks like a shorter stream. Independently verify
expected counts or a signed end-of-stream record if completeness matters.

## Use a local callback

```python
from traffic_weights import Receiver, Schema, paired_event

schema = Schema("desk-example-v1", 2, ["assist", "dispatch"], 1)
receiver = Receiver(schema)  # backend="inductor" enables compilation
target = "4603780726b4728c6c2e8952794f97bf9da10dd3f7311f7341ed12ccbc912c58"


def on_completed_pair(request, response):
    joined = paired_event(request, response)
    snapshot = receiver.admit(joined)
    if snapshot.sha256 == target:
        return receiver.count, snapshot.predict([4, 5])
    return None


on_completed_pair({"id": "sample-1", "features": [1, 0]}, {"id": "sample-1", "answer": "assist"})
hit = on_completed_pair(
    {"id": "sample-2", "features": [0, 1]}, {"id": "sample-2", "answer": "dispatch"}
)
assert hit[0] == 2 and hit[1]["label"] == "dispatch"
```

The incoming request here already contains only permitted features.
Filter raw headers, identity, credentials and private text before calling
the receiver. The learner is a single-writer object. Serialize updates
and inspect `receiver.state` before the first callback if initialization
is a possible target. The CLI checks initialization automatically.

A model with dimension $d$ and $K$ classes stores an FP64 inverse of
size $d^2$ and a $K$ by $d$ weight matrix. A 2,048-dimensional inverse
occupies 32 MiB before temporaries. The classifier update costs
$O(d^2+Kd)$ per event, plus validation, hashing and logging. The exact
duplicate set grows with event count. The CLI retains probes and hit indexes.
Set a session boundary, enforce an event budget and apply a retention policy
to every derived artifact. Treat embeddings and trained weights as potentially
sensitive. The example does not implement deletion of individual observations.

## Register and test a target

Register a trusted target *before* the comparison run. Create it with an
independent calculation, an approved reference run or a signed model
release. Record the expected feature map, label order, model configuration
and numerical runtime. Compare all 64 lowercase hexadecimal digits. A
digest supplied by the same untrusted peer provides no independent trust.

From the repository root, run the quick example in the README, then reload
the matching and final states.

```bash
python -m traffic_weights predict --model runs/first/matched.twhead --expected 4603780726b4728c6c2e8952794f97bf9da10dd3f7311f7341ed12ccbc912c58 --probes examples/three-events/probes.jsonl
python -m traffic_weights compare --left runs/first/matched.twhead --right runs/first/final.twhead --probes examples/three-events/probes.jsonl
```

The `compare` command requires identical schemas. It reports direct record
equality, cosine of flattened matrices, per-probe predictions and a
[margin check](../PROOFS.md#5-a-sufficient-behavioral-guarantee-at-a-fixed-input).
`null` denotes an undefined cosine when a norm is zero. Failure of a margin
check means that sufficient condition did not hold. Read the two actual
predictions before drawing a conclusion.

The CLI writes `target_match: null` while no target is registered. With
a target, `exact_updates` contains every matching step, even repeated
ones. The first hit and the final state have their own `.twhead` files.
A matching step records its predictions directly in the trajectory.

### Binary layout of a `.twhead` file

1. The ASCII bytes `traffic-weights/readout-v1` and one zero byte.
2. An unsigned little-endian 32-bit byte length for the header.
3. An ASCII JSON object with keys `schema` and `spec`, serialized with
   Python's `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
   The specification is `unit-l2/centered-label/ridge/no-bias/fp32-v1`.
   The ridge value is represented as a Python float.
4. Exactly $K d$ finite little-endian FP32 values in row-major order,
   one row for each label in order.

The identity is SHA-256 over that full record. Signed zeros can give
different bytes. Each file is a non-executable inference snapshot.
To resume training, the FP64 inverse, FP64 weights and seen IDs are also
needed. This version rebuilds training state by replay. Raw bytes from
an arbitrary network stream are never parsed as a model.

## Optional real Theta-3B comparison

The public release conditions on a tensor's **name and shape** through
a table of layer embeddings. This package includes a small index of
eligible shapes for two classification layer names. Check it locally
before downloading anything. Each reported pair means rows (classes)
followed by columns (features).

```bash
python -m traffic_weights shapes --classes 3
```

The two-dimensional teaching example cannot be embedded using this
pinned table. The text example above has three labels and 1,024 features
and uses `score.weight`. The adapter selects that name when present,
otherwise `classifier.weight` if the pinned metadata includes it. It
rejects unsupported shapes before loading the model. We never rename a
classifier as an unrelated layer or pad its parameter dimensions to force
a match. The research readouts have a comparable feature basis only when
they use the same feature map and class order.

Run the text example above first so that `runs/text/` contains the match
at six observations and the final state at nine. Use the tested Linux CPU
stack. The explicit download below retrieves the pinned model, configuration
and preprocessing files, about 14.82 GB in all. Leave room for package
caches, RAM and temporary work. The CLI does not download model weights.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install ".[theta]"
python models.py ./models --only theta-3B --download
python -m traffic_weights embed --model runs/text/matched.twhead --theta ./models/theta-3B --out runs/text/hit.npz
python -m traffic_weights embed --model runs/text/final.twhead --theta ./models/theta-3B --out runs/text/end.npz
python -m traffic_weights compare --left runs/text/matched.twhead --right runs/text/final.twhead --probes examples/text-queue/probes.jsonl --left-theta runs/text/hit.npz --right-theta runs/text/end.npz
```

The two measured descriptors are bundled as
[`text-example-hit.npz`](../results/text-example-hit.npz) and
[`text-example-end.npz`](../results/text-example-end.npz).
If you have the two original readout hashes from the example, you can
run the following comparison directly without any Theta installation.

```bash
python -m traffic_weights compare --left runs/text/matched.twhead --right runs/text/final.twhead --probes examples/text-queue/probes.jsonl --left-theta results/text-example-hit.npz --right-theta results/text-example-end.npz
```

Both snapshots made the same three decisions. The raw weight cosine was
0.837529. The ordered and pooled Theta cosines were 0.607267 and 0.741370.
The margin criterion certified two of those three equal choices. See
[the comparison](../results/text-example-compare.json). Three easy probes
are enough to illustrate the interface. They cannot establish accuracy.

The adapter checks all six files against pinned SHA-256 values before
loading the model. It wraps the classifier in a bias-free layer, retains
valid ordered posterior means and checks scalar coverage and order
against the input tensor. A descriptor includes the source digest, schema
and Theta revision. A descriptor's metadata alone cannot authenticate its
origin. Use trusted local files. With the official files locally available,
`python scripts/theta_index.py ./models/theta-3B` independently checks
the packaged shape list against the release index.

For the real four-class experiment, run `python scripts/bridge.py --out runs/shared`
after installing `requirements-replay.txt`. Pass `runs/shared/final.twhead`
as the model. The research archive separately stores ordered descriptors
for the 4 × 2,048 heads. The study's tensor fingerprint and the package's
schema-bearing digest deliberately use different encodings.
