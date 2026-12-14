# Research notes and sources

The numbered notes explain what each source contributes. The measurements in this lab are original experiments. Source numbers in the report use the same index. A model card establishes provenance, and a research result holds within its own evaluation setup. Neither implies the measured outcomes here.

## What Theta can measure

**[01] [Introducing Theta](https://weightspacelabs.ai/theta/)**

Knyazev et al. · Weight Space Labs research release, 8 Dec 2026

Sections 2 and 5 describe the weight tokenizer, conditional VAE and evaluation. The 50,000-model map used Theta-1B. Its domain-neighbor result cannot establish policy identity. A small GPT-2 reconstruction also lost next-token performance.

**[02] [Theta-3B checkpoint](https://huggingface.co/weightspacelabs/theta-3B/tree/c77103ee498173e4edc96278fc4fcf2957be4cb4)**

Weight Space Labs · official release, revision c77103ee

This is the exact encoder and decoder release used here. The preprocessing assets contain the name-and-shape embedding table. Text generation and packet reassembly are outside its interface.

**[03] [Embedding a new model](https://github.com/weightspacelabs/theta/blob/c9470aa79ac184383f16e84f5997c61d884c8668/notebooks/embed.ipynb)**

Weight Space Labs · official embed notebook, commit c9470aa7

The example concatenates valid latent tokens and takes their mean. This motivates the pooled comparison. Ordered and row-centered alternatives are experiments in this lab.

**[04] [Weight-space inference library](https://pypi.org/project/wsl-theta/1.0.2/)**

Weight Space Labs · wsl-theta 1.0.2

The package implements tokenization, windowing, conditioning and reconstruction. The bundled lab uses local checkpoints, the posterior mean and unconditional decoding.

**[05] [Towards Scalable and Versatile Weight Space Learning](https://arxiv.org/abs/2406.09997)**

Schürholt, Mahoney & Borth · 2024

SANE treats weights as sequences and learns reusable representations. A downstream task still needs a target metric and evaluation data.

**[06] [WeightCLIP](https://arxiv.org/abs/2607.03551)**

Asefaw et al. · preprint, 2026

Dataset-to-model alignment is a real research direction. The reported vision model collections share an architecture within each collection. The work gives no evidence that arbitrary Internet bytes map to a unique LLM.

**[07] [Git Re-Basin](https://arxiv.org/abs/2209.04836)**

Ainsworth, Hayase & Srinivasa · ICLR 2023

Hidden-unit permutations can preserve a network function. This motivates the whole-model MLP permutation control. Permuting output codes while leaving their meanings fixed has a different effect.

**[08] [Predicting Neural Network Accuracy from Weights](https://arxiv.org/abs/2002.11448)**

Unterthiner et al. · 2020, revised 2021

Supervised predictors can estimate properties from weights in a defined model collection. Predicting an aggregate score does not recover every completion or authenticate a release.

## How to test behavior

**[09] [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)**

Hinton, Vinyals & Dean · 2015

Distillation motivates training a student from outputs. Here only the chosen queue crosses the boundary. The experiment uses hard-label imitation and has no teacher probabilities in its loss.

**[10] [Fed3R](https://iris.polito.it/handle/11583/2990259)**

Fanì, Caputo & Ciccone · NeurIPS workshop, 2023

Frozen features and a recursive ridge classifier support inexpensive updates. This lab uses the single-stream normal equations with centered one-hot targets. It does not use federated clients.

**[11] [Model Equality Testing](https://arxiv.org/abs/2410.20247)**

Gao, Liang & Guestrin · ICLR 2025

The authors formulate model comparison as a two-sample output-distribution test. For a stochastic service, compare repeated samples under fixed settings. Failure to reject equality cannot prove identical weights.

**[12] [Behavioral Fingerprints for LLM Endpoint Stability and Identity](https://arxiv.org/abs/2603.19022)**

Leshin et al. · preprint, 2026

An endpoint can remain available even as its output distribution changes. Tokenization, serving software, routing, precision and caching belong in an investigation of drift.

**[13] [Auditing Model Substitution in LLM APIs](https://arxiv.org/abs/2504.04715)**

Cai et al. · preprint, 2025

The analysis distinguishes software observations from a trustworthy execution guarantee. A cooperative process reporting its own state remains inside the trusted boundary.

**[14] [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/)**

Ribeiro et al. · ACL 2020

Capability tests and controlled changes motivate disjoint intents, multiple phrasings, ambiguous requests and deliberate code changes. The shop examples were written for this experiment.

**[15] [Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html)**

Kornblith et al. · ICML 2019

Linear centered kernel alignment compares the geometry of representations on shared examples. The prompt experiment also checks the actual decisions.

**[16] [A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511)**

Angelopoulos & Bates · 2021, revised 2022

The calibration rule uses a finite-sample order statistic on intent groups. Designed differences across splits make coverage descriptive in this experiment.

**[17] [Permutation p-values should never be zero](https://arxiv.org/abs/1603.05766)**

Phipson & Smyth · 2010

The simulation uses the plus-one correction for random permutations. Its null is exchangeability under the specified shuffling rule.

**[18] [Game-Theoretic Statistics and Safe Anytime-Valid Inference](https://arxiv.org/abs/2210.01948)**

Ramdas, Grünwald, Vovk & Shafer · 2023

Nonnegative test supermartingales and Ville’s inequality motivate the sequential alert. Its nominal bound depends on a conditional error assumption that the data cannot verify.

## Transport, trust and tools

**[19] [TLS 1.3, Appendix E.3](https://www.rfc-editor.org/rfc/rfc8446.html#appendix-E.3)**

IETF · RFC 8446

Encryption protects application content. Traffic analysis can still exploit timing and sizes. This experiment compares application body lengths and makes no claim of identical encrypted traces.

**[20] [Digest Fields](https://www.rfc-editor.org/rfc/rfc9530.html)**

IETF · RFC 9530

A digest is an integrity primitive. The receiver needs an independently trusted reference for authenticity. A hash supplied in the same untrusted transfer is insufficient.

**[21] [HTTP Message Signatures](https://www.rfc-editor.org/rfc/rfc9421.html)**

IETF · RFC 9421

An operator can sign selected message components and a content digest, with a policy for key trust and freshness. This is a deployment option. The lab uses local pins and TLS.

**[22] [Remote attestation architecture](https://www.rfc-editor.org/rfc/rfc9334.html)**

IETF · RFC 9334

Remote claims need a trusted verifier and a fresh link between measurements and a response.

**[23] [Safetensors format](https://github.com/huggingface/safetensors#format)**

Hugging Face · format specification

The header records named types, dimensions and data offsets. The receiver checks full files using a pinned layout. Canonical tensor digests are a local format defined in this project.

**[24] [torch.export](https://docs.pytorch.org/docs/2.9/export.html)**

PyTorch 2.9 · export documentation

Export provides a constrained tensor graph. The typed event record and the executable tensor graph play different roles.

**[25] [torch.compile](https://docs.pytorch.org/docs/2.9/generated/torch.compile.html)**

PyTorch 2.9 · compiler documentation

The lab compares eager and Inductor decisions for fixed-shape full graphs.

## Models, evaluation and refinement

**[26] [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/a07cc9a04f16550a088caea529712d1d335b0ac1/README.md)**

Hugging Face · model card, revision a07cc9a0

This is the language model behind the synthetic labeling service. The four-letter decision rule, prompt, precision and evaluation belong to the lab.

**[27] [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md)**

Sentence Transformers · model card, revision 1110a243

Mask-aware mean pooling and normalization yield 384 dimensions per request.

**[28] [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/README.md)**

Qwen team · model card, revision 97b0c614

The second independent test uses left padding and the normalized last token with a task instruction. It does not receive the labeling model’s prompt or hidden values.

**[29] [Customer support training dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/blob/430d1a89bd93bd1fa23c16f29dd53e73f0087443/README.md)**

Bitext Innovations · dataset card, revision 430d1a89

The 26,872 hybrid synthetic pairs span 27 intents. Only instructions and intent groupings enter the two separate evaluation samples. Queue choices come from the local SmolLM3 service.

**[30] [Community Data License Agreement, Sharing 1.0](https://cdla.dev/sharing-1-0/)**

Linux Foundation · terms, sections 1.11 and 3.5

The lab distributes aggregate results. Reruns require the original licensed file separately.

**[31] [Refining the weight reconstruction](https://github.com/weightspacelabs/theta/blob/c9470aa79ac184383f16e84f5997c61d884c8668/notebooks/refine.ipynb)**

Weight Space Labs · official refine notebook, commit c9470aa7

The decoder stays fixed while Adam adjusts the latent tensor against the original weights. This additional information is available in the small-model experiment.

## Compiler choices, framing and sequence evaluation

**[32] [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](https://pytorch.org/assets/pytorch2-2.pdf)**

Ansel et al. · ASPLOS 2024, doi.org/10.1145/3620665.3640366

Graph capture and TorchInductor provide a real tensor compiler. We exported and compiled both the receiver update and a fixed-shape language model forward pass.

**[33] [An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511)**

Kim et al. · ICML 2024

LLMCompiler plans and schedules function calls. This use of the word compiler concerns tools and dependencies. No external tool plans are needed to ingest our events.

**[34] [Meta Large Language Model Compiler: Foundation Models of Compiler Optimization](https://arxiv.org/abs/2407.02524)**

Cummins et al. · Meta AI, 2024

These models study code optimization using LLVM IR and assembly. They do not turn network messages into the parameter state of the service that emitted them.

**[35] [HTTP/2, streams and message framing](https://www.rfc-editor.org/rfc/rfc9113.txt)**

IETF · RFC 9113, sections 5 and 8.1, 2022

An application using HTTP/2 can have multiple in-flight requests on the same connection. Join messages by their proper stream and application identity.

**[36] [HTTP/3, requests and responses](https://www.rfc-editor.org/rfc/rfc9114.txt)**

IETF · RFC 9114, sections 4.1 and 6.1, 2022

HTTP/3 carries each request and response on a QUIC stream. Process the final reassembled application message. Only the simpler local HTTP/1.1 case was implemented here.

**[37] [Reproducibility](https://docs.pytorch.org/docs/2.9/notes/randomness.html)**

PyTorch 2.9 · randomness and deterministic algorithms

An identical seed cannot guarantee equal tensors across platforms and releases. A failed digest check on a new host needs a numerical investigation.

**[38] [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099)**

Bengio, Vinyals, Jaitly & Shazeer · NeurIPS 2015

True prefixes and self-generated prefixes give different sequence-prediction conditions. This motivates two evaluation modes. Our training used true prefixes throughout.

## Building and checking the receiver

**[39] [AOTInductor for exported PyTorch models](https://docs.pytorch.org/docs/2.9/torch.compiler_aot_inductor.html)**

PyTorch 2.9 · ahead-of-time compilation and loading

The release packages a compiled graph as a .pt2 artifact. Our fresh builds run on CPU. An executable has a separate identity and trust requirement from its source tensors.

**[40] [Feature Hashing for Large Scale Multitask Learning](https://arxiv.org/abs/0902.2206)**

Weinberger et al. · ICML 2009, revised preprint 2010

Section 2 introduces signed hashing. We use a fixed feature map for short requests. Its BLAKE2b convention, dimensions and results are specific to this implementation.

## Model file transfer and early evaluation

**[Pythia](https://arxiv.org/abs/2304.01373)** and the
[release repository](https://github.com/EleutherAI/pythia)

The public training checkpoints permit a comparison across both size and
step. The paper describes the original suite. The 14M and 31M releases used
here are later additions. Shared training trajectories limit the strength
of any cross-model claim. [Exact pins](progressive/releases.json)

**[Predicting Neural Network Accuracy from Weights](https://arxiv.org/abs/2002.11448)**
and [Equivariant Architectures for Learning in Deep Weight Spaces](https://arxiv.org/abs/2301.12780)

These studies motivate testing learned representations against simple
statistics. A prefix of serialized vocabulary weights is a much narrower
input than a complete network. Permutations and different model families
can change the relationship between statistics and behavior.

**[Any-Precision LLM](https://arxiv.org/abs/2402.10517)** and
[Matryoshka Quantization](https://arxiv.org/abs/2502.06786)

Multi-precision representations and nested precision are established
prior work. The [local codec](progressive/WIRE.md) explores a reversible
file delivery order, explicit byte accounting and prefix-only evaluation.
It uses no calibration or retraining. It does not reproduce these papers'
algorithms, kernels or performance claims.

**[GPTQ](https://arxiv.org/abs/2210.17323)** and
[LLM in a flash](https://arxiv.org/abs/2312.11514)

Post-training quantization and storage-aware inference offer stronger
engineering alternatives than a naive byte split. The uniform block
control here is intentionally simple. No comparison with trained or
hardware-optimized quantizers has been run.

**[Safetensors layout](https://github.com/huggingface/safetensors#format)**,
[GGUF layout](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
[HTTP range semantics](https://www.rfc-editor.org/rfc/rfc9110#section-14)
and [TLS 1.3 records](https://www.rfc-editor.org/rfc/rfc8446#section-5)

The first two describe recognizable file structures. HTTP ranges make
prefix-only experiments possible. TLS explains why the observer sits
inside the recipient's application boundary and sees no encrypted traffic.

**[Ed25519](https://www.rfc-editor.org/rfc/rfc8032)** and
[cryptography verification API](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/)

The optional [signed-review example](traffic_weights/review.py) verifies
a specific key and claim locally. Signature validity alone cannot evaluate
a model or the reviewer's judgment.
