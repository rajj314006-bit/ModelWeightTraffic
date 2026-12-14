# Model and code provenance

The original code is licensed under the [MIT License](LICENSE). Third-party
materials retain the terms listed below.

This is a local research demonstration built with the open SmolLM3-3B model,
the all-MiniLM-L6-v2 sentence encoder, and the Theta-3B weight-space model.
The synthetic requests were written for this experiment. The archives contain
small derived arrays, the four answer rows taken from SmolLM3-3B,
synthetic subject lines generated with that model, small locally trained
models and human-readable exported operator graphs. There are no full third-party model checkpoints,
executable compiled kernels, private requests, or API keys in the package.
No model publisher endorses the experiment or its conclusions.

- [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) and
  [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  are distributed under the Apache License 2.0. The Hugging Face Transformers
  SmolLM3 implementation carries the notice "Copyright 2025 The HuggingFace
  Inc. team. All rights reserved." Our four-choice graph is an exported,
  constrained derivative of its forward path. We substituted a four-token
  projection and used fixed-size input buckets. See licenses/Apache-2.0.txt.
- [Theta-3B](https://huggingface.co/weightspacelabs/theta-3B) and its
  [inference library](https://github.com/weightspacelabs/theta) are under the
  MIT license. Copyright (c) 2026 WeightSpace Labs. See
  licenses/WeightSpace-Labs-MIT.txt. The file
  `traffic_weights/theta-shapes.json` is a reduced list of supported
  dimensions derived from the pinned `preprocessing/lape_index.json`.
  It contains shape pairs only.
- The pinned repository revisions, exact files and content hashes are in
  data/releases.json. SHA-256 values of serialized tensors and measured
  model roots are recorded in results/receipts.json. These fingerprints
  describe this experiment on the listed releases.

The follow-up compares [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
under Apache 2.0. Its separate pin file is data/qwen-release.json. This
model is used as an independent feature source. Its full release is not
included in the measured transfer receipt.

The self-contained byte transformer, byte-target.safetensors and
subject-target.safetensors were created in this experiment. The decoded and refined versions are
reconstructions produced with the public Theta model. src/refine.py adapts
the objective and optimization loop from [the official refinement notebook](https://github.com/weightspacelabs/theta/blob/c9470aa79ac184383f16e84f5997c61d884c8668/notebooks/refine.ipynb).
The original MIT copyright and license appear in licenses/WeightSpace-Labs-MIT.txt.
The included small weights and summaries are research artifacts.

The two out-of-sample validations use the hybrid synthetic
[Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
© Bitext Innovations, 2024, [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
Only aggregate computational results are included for these checks.
The archive excludes raw Bitext prompts and answers. Source metadata, SHA-256
and sampling procedures are recorded in src/external.py and src/shift.py.

## Model download study

The additional public releases list Apache 2.0 in their pinned model
metadata. The repository contains identifiers, digests, computed features,
model decisions on synthetic text and evaluation summaries. It excludes
the external checkpoint files, downloaded prefix bodies and tokenizers.

- EleutherAI [Pythia](https://github.com/EleutherAI/pythia), 14M, 31M, 70M and 160M at 24 steps each.
- Hugging Face [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M).
- [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
- [Bartowski's GGUF conversion of SmolLM2-135M-Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) for an HTTPS file check only.

[Checkpoint pins](progressive/releases.json) · [GGUF pin](progressive/gguf.json)
· [Local public catalog](traffic_weights/public-weights.json). The MIT
license covers the original implementation. Each publisher's terms
continue to apply to the underlying assets. The local checker has no
affiliation with the services used for integration checks.
