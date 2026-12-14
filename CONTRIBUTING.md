# Working with the repository

The repository contains a small general receiver and a fixed research
snapshot. Keep the boundary visible when changing either one. Run research
reruns in a separate output directory. Keep third-party checkpoints,
local credentials, captured traffic and private data out of Git.

## Start from the download

The source ZIP and Git bundle carry the same tracked files. Choose one.
A bundle preserves the prepared main branch. A ZIP gives you files for
your own first commit.

### Git bundle

Run these commands from the directory containing the download. Cloning
a local bundle does not contact a Git host.

```bash
git clone traffic-weight-lab.bundle traffic-weight-lab
cd traffic-weight-lab
git fsck --full
python -I scripts/checksums.py
git status --short
```

Git may configure the local bundle as `origin`. Inspect `git remote -v`.
Use a separate remote name such as `github` for publishing.

### Source ZIP

Extract the ZIP, then start at its top-level `traffic-weight-lab` folder.
Check the files **before** making edits.

```bash
python -I scripts/checksums.py
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Add traffic weight experiments and reproducible receiver"
```

### Publish under your account

Read [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). Preserve the bundled
third-party notices. Create an empty repository on GitHub with the
visibility you intend. Leave its README, license and ignore-file options
unchecked so the local branch is the initial history. Replace `YOUR_ACCOUNT`
in the command below. Review the remote and branch before the final push.

```bash
git remote add github https://github.com/YOUR_ACCOUNT/traffic-weight-lab.git
git remote -v
git status --short
git log -1 --oneline
git push -u github main
```

The last command publishes the committed branch using your configured
Git credentials. Keep credentials out of URLs, examples and commits.
For a repository with an existing history, integrate by a normal branch
and pull request instead. No force push is required.

## Development checks

Use an isolated Python environment. `make verify` is the clean-release
check. After source edits, run `make test proofs demo`. The full dependency
set in [REPRODUCE.md](REPRODUCE.md) adds `make test-all`. Use `make compile`
for the optional CPU compiler and `make check-web` for Node-based inference
checks. For style, run `ruff check .` and `ruff format --check .`.

The root `SHA256SUMS` describes one source snapshot. It will report changes
after intentional edits. To prepare a new list, stage the intended files,
review `git diff --cached --stat`, then run the following. The script hashes
the Git index, excludes the manifest itself and refuses staged links and
submodules. Commit the reviewed list along with your changes.

```bash
python scripts/manifest.py
git add SHA256SUMS
python -I scripts/checksums.py
```

Extra untracked files are outside the list. The checksums are useful
for integrity. For publisher authentication, sign the reviewed commit
or release using a key trusted independently by recipients.

## Extending the experiments

- State which inputs are visible to the learner, evaluator and reference
  bank. Keep labels and features for evaluation disjoint from fitting.
- Record the recipe, training state, target and probe suite before the
  run. Include a negative control and at least one simpler predictor.
- For a new weight representation, preserve its alignment and describe
  all pooling. Compare behavior under the same prompt and decoding rule.
- Report misses, changed outputs and failures. Preserve original measurements
  when the protocol changes. Update the methods, tests and source notes.
- Treat the example access controls as local research defaults. Do a
  privacy and service-specific review before using real application events.


## Build the two receiver downloads

The Python wheel and the ZIP application include the same general
receiver, MIT notices and reduced Theta support tables. Each depends on
NumPy. The full source archive includes the examples, experiments and
proofs. If you downloaded just the wheel or the portable application, try
one of the following in the directory containing your download.

```bash
python -m pip install ./traffic_weight_lab-0.1.0-py3-none-any.whl
traffic-weights --help
```

```bash
python -m pip install "numpy>=1.26,<3"
python traffic-weights.pyz --help
```

To reproduce the small packages from source, use a fresh checkout of
the same revision. The reference wheel used CPython 3.12.14 on Linux,
pip 25.0.1, setuptools 84.2.1, wheel 0.48.0 and the fixed ZIP timestamps
below. Compiler packages for a given CPU are built separately.

```bash
python -m pip install pip==25.0.1 setuptools==84.2.1 wheel==0.48.0
python scripts/build.py
SOURCE_DATE_EPOCH=1767225600 python -m pip wheel --no-index --no-deps --no-build-isolation . -w dist
```

Compare the outputs to the companion `SHA256SUMS.txt` for that release.
The root `SHA256SUMS` is for the source tree. Packaging tools and
compression libraries can change archive bytes across environments.
