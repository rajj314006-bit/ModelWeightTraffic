# Checking model downloads without a browsing log

A browser, command-line client or model hub already has the plaintext it is
saving. That is the practical place to recognize weight files across sites.
The small local checker in this repository takes bytes or a user-selected
local path. It has no network client, URL input, administrator requirement,
certificate installation, automatic deletion or remote reporting mechanism.

A shared network observer usually sees ciphertext under
[TLS 1.3](https://www.rfc-editor.org/rfc/rfc8446#section-5).
Traffic volume, timing and a hostname cannot establish what a model will
do. This design leaves transport encryption intact. Participation is local
and optional. Anyone can publish weights or their own evaluations.

```text
User's client downloads from a chosen source over HTTPS
    │
    ├── Application integration   forward-only decrypted body → inspect_stream
    └── File integration          a dedicated staging folder → watch
                                      │
                              possible tensor container
                                      │
                     short prefix → zero, one or many candidates
                                      │
                       final size and SHA-256 → file identity
                                      │
                 optional signed tests covering all selected materials
                                      │
                    user decides whether and how to load locally
```

## Try it offline

Use Python 3.11 or newer. From the repository root, install the core package
or use an environment that already has NumPy. Windows Command Prompt example

```bat
py -m pip install .
py -m traffic_weights.guard check data\replay\base_128.safetensors
mkdir "%USERPROFILE%\ModelInbox"
py -m traffic_weights.guard watch "%USERPROFILE%\ModelInbox"
```

In a second window, copy a repository example into that empty directory.

```bat
copy data\replay\base_128.safetensors "%USERPROFILE%\ModelInbox\sample.bin"
```

On macOS or Linux the same check works with a local folder.

```bash
python -m pip install .
python -m traffic_weights.guard check data/replay/base_128.safetensors
mkdir -p ./runs/inbox
python -m traffic_weights.guard watch ./runs/inbox
# From a second shell in the repository
cp data/replay/base_128.safetensors ./runs/inbox/sample.bin
```

Use **Ctrl+C** to stop. `--seconds 60` limits a watch to about a minute.
`--names` explicitly includes local base names. By default the checker shows
temporary item numbers, technical status, byte counts and any matching public
labels. No local path or URL is included. Labels can still reveal which
model a person picked. Keep console output private.

The watcher observes newly created or changing regular files directly inside
one selected folder. It ignores unchanged old files, subfolders, symlinks,
hard-linked files and special files. It reads up to eight initial bytes of
a changed file, then only enough to check a supported header and a small
sample. A candidate of the right length is fully hashed after an unchanged
poll. A result applies to that snapshot. An atomic rename can appear as
a new item. Browser file locks, preallocation and rapid renames can postpone,
duplicate or prevent an observation. Use a dedicated, trusted local directory
with no untrusted writers. Watch mode is advisory and cannot stop a loader.

## Check a stream or integrate a downloader

When a cooperating application already has a plaintext body, checking it
before any filename exists avoids the polling race. The callback sees the
format and potential identities before end-of-stream. This simple example
uses a file as the input stream.

```python
from traffic_weights.artifacts import Catalog, inspect_stream

registry = Catalog.bundled()
with open("data/replay/base_128.safetensors", "rb") as body:
    final = inspect_stream(body, registry, notify=print)
print(final)
```

For a binary pipe, use `python -m traffic_weights.guard stream`. Add
`--save-new PATH` to relay the streamed bytes to a **new** file, including
unrecognized, incomplete and mismatching bytes. Never open that file
automatically. Use a binary-safe pipe. Older Windows PowerShell versions
can transcode binary pipelines. A direct file check works on Windows without
a pipe. On a POSIX shell or in Windows Command Prompt, this test sends the
repository fixture over standard input.

```bash
python -m traffic_weights.guard stream --require-match < data/replay/base_128.safetensors
```

Reporting returns zero on a completed inspection. With `--require-match`,
`check` or `stream` returns 3 unless the **entire** file matches. Exit 2 means
an invocation or I/O error. The caller decides how to handle the result.
A failed transfer can leave a partial output file. The checked file could
also change later. A production loader should validate a private immutable
copy, hold the same handle during use, and verify the complete bundle again
after any change.

## What the results mean

| Event or status | Evidence | Reasonable next action |
| --- | --- | --- |
| `format_candidate` | A supported safetensors layout or the fixed GGUF preamble | Wait for more bytes |
| `prefix_match` | Header and first 32 KiB of payload match local entries | Show provisional candidates only |
| `byte_match` | Complete size and SHA-256 agree with a local entry | Check the rest of the release and the applicable tests |
| `incomplete` or `header_only` | Required bytes are missing | Wait for completion |
| `digest_mismatch` or `length_mismatch` | Content differs from expectations | Check whether the transfer is complete and verify against the publisher |
| `unlisted` | Recognizable container, no matching local reference | Investigate locally if desired |
| `unsupported`, `unrecognized` or `insufficient_data` | No supported conclusion | Do not infer what the content is |
| `previous_match_invalidated` | A previously matched file changed or disappeared | Discard its earlier result |
| `changed_during_check` | The observed snapshot moved or changed | Recheck a stable copy |

A partial file report can include `candidates` while its status is
`incomplete`. A prefix is provisional even if only one name appears.
Ordinary tensors can hold data unrelated to machine learning. No status
means the file is safe, dangerous, legally restricted, or free of defects.

The [safetensors reader](https://github.com/huggingface/safetensors#format)
accepts a bounded subset of dense types, a header up to 4 MiB, up to
100,000 tensors, at most 32 axes and contiguous nonoverlapping offsets.
It never deserializes Python objects. The
[GGUF check](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
recognizes the little-endian v2/v3 preamble and plausible counts. It does
not parse the GGUF metadata or tensor table. It samples 32 KiB after the
24-byte preamble. A full cryptographic match still covers the whole file.

Archives, application-layer encryption, unsupported formats, memory-only
downloads, files saved elsewhere and streams that never reach the client
are outside this observer's coverage. Multipart or out-of-order downloads
may be identifiable only after reassembly. A web service that sends only
generated text never transfers the model weights to this checker.

## Keep the trust decision local

The [bundled list](../traffic_weights/public-weights.json) contains
fingerprints of repository fixtures and public study files. Users remain free to
load models outside this reference list. Its credibility depends
on the copy of the repository you obtained. No list update is fetched.
Use independently verified files to build your own. Registration assigns
neutral labels in input order. This example creates a new catalog.

```bash
python -m traffic_weights.guard register local-pins.json data/replay/base_128.safetensors
python -m traffic_weights.guard --catalog local-pins.json check data/replay/base_128.safetensors
```

Optionally add `--catalog-sha256 HEX` before the command to pin the exact
catalog bytes to a digest obtained independently. A custom catalog replaces
the bundled one. A digest taken from the same untrusted download cannot
establish the identity of its publisher. Only share a catalog deliberately.
Hashes of private artifacts can themselves reveal sensitive information.

### Independent, signed evaluations

A reviewer can sign a narrow, measurable claim using
[Ed25519](https://www.rfc-editor.org/rfc/rfc8032). Users choose which public
keys to rely on and can compare conflicting assessments. No signing service,
shared gatekeeper, device identifier or online approval request is involved.

```bash
python -m pip install ".[review]"
python -m progressive.review_demo
```

The demonstration recomputes a restricted four-choice test, generates a
temporary key in memory, signs the count, verifies four files and rejects
six negative controls. It establishes no real-world reviewer identity.

For a real evaluation, use a public key verified independently of the model
and review. Supply local file roles explicitly. This illustrative invocation
expects a reviewer statement covering exactly the two named roles.

```bash
python -m traffic_weights.review evaluation.json --key TRUSTED_PUBLIC_KEY_HEX \
  --file weights=model.safetensors --file tokenizer=tokenizer.json
```

The [reference signer](../traffic_weights/review.py) signs the domain bytes
`ModelWeightTraffic/offline-review/v1` followed by a zero byte and the
canonical statement. The strict statement contains Unix timestamps, named
materials with full sizes and SHA-256, a suite, criterion, method digest and
integer count and denominator. The [demo](../progressive/review_demo.py)
shows its construction. The verifier accepts the configured key only,
checks the validity window, requires the same set of roles and checks all
supplied file hashes. It never opens a path supplied by the statement.
Review results are printed as data and never executed.

A signature authenticates a claim. The signer may be mistaken or dishonest.
Verify the test method separately. The signed roster may omit something
important. For a real release include every shard, config, tokenizer,
prompt template, adapter, runtime and evaluation procedure that affects
the claim. A changed adapter, new prompt or different sampler can change
behavior. Never enable remote code merely because the weights matched.
The prototype provides no key discovery, secure clock, revocation or rollback
protection. Use independent channels to manage trusted keys and fresh reviews.

## A rollout that preserves user choice

1. **Publish once.** Authors distribute ordinary files and optional signed
   manifests. Independent reviewers publish reproducible scoped tests.
   Mirrors can host the same bytes with no integration.
2. **Check locally.** A client inspects the plaintext it owns. Keep catalogs
   on device. A preinstalled catalog needs no per-download network lookup.
   Hashing is linear in received bytes. Prefix lookup is indexed by digest.
3. **Explain uncertainty.** Present identity, integrity, review provenance
   and observed behavior separately. Offer continue, inspect, run isolated,
   or cancel. Unknown models remain available. A research prediction never
   triggers automatic blocking.
4. **Respect limits.** Use low-privilege sandboxed evaluation with network
   access disabled for untrusted artifacts. Never load unknown executable
   formats in the observer. Keep staging space and time bounded. Measure
   missed transfers, false alerts, CPU, disk reads and added latency locally.
5. **Support accountable deployment.** For managed devices publish the
   exact scope and policy, provide review and appeal, permit independent
   audits, and minimize retention. Do not log ordinary browsing. Where users
   cannot choose, clearly disclose who controls the device and the limits.

A network-wide mandate to inspect all traffic would lose the privacy and
coverage properties above. A local checker is useful precisely because the
user or a responsible device operator controls the application boundary.

[Measured controls and public HTTPS receipts](../progressive/evidence/downloads.json)
· [Reproduction code](../progressive/guard_trials.py)
· [Repository overview](../README.md)
