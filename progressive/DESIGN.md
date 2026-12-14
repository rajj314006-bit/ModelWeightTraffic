# Implementation decisions for the precision experiment

After verifying the wire round trip and comparing the unmodified 135M CPU
loader against Transformers, before measuring approximate model behavior,
we fixed these details for study B.

* Use the complete, decoded 16-bit stage as the comparator. Verify every
  weight shard byte for byte via SHA-256, including the original file header.
  Cross-check the decoded 3B model against the earlier routing and generation
  records. Use identical inference settings across stages.
* Evaluate full-vocabulary top-1 under teacher forcing and bits per UTF-8 byte
  on the original 192 test requests for all four BF16 models. Use the same
  192 requests with the original constrained routing and unconstrained subject
  prompts on SmolLM3-3B. Generate up to 12 tokens with EOS counted as a decision.
  Also report early agreement broken down by routing logit gap at fixed cutoffs
  0, 1, 2, 4 and 8. These are descriptive slices, never safety thresholds.
* Report uniform signed group quantization at 4, 6, 8 bits including a BF16
  maximum per 64 entries and the top byte at 8 bits. Both are idealized byte
  counts with no exact suffix. They serve as accuracy controls. Only the
  precision ladder actually transmits refinements.
* Include original safetensors headers, raw vectors, group maxima and all
  escape payload bytes in the model stream. Separate a small pinned stage
  manifest, preinstalled model configuration, tokenizer, framing and network
  overhead. Publish actual file sizes and the denominator for each percentage.
* For timing, use SmolLM2-135M with the first 8 probe strings, 2 CPU threads,
  4- and 8-bit prefixes, a paced 50 Mbit/s application stream and an unpaced
  control. Measure the available time after the prefix, including verification,
  construction and inference in the receiver. A pause at a boundary is a
  functional demonstration only. Report a measured deadline miss as a miss.
  Additional timing runs or experiments are exploratory.
