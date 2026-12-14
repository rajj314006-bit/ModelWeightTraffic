"""Editorial record of sources, with short, bounded claims and publication links."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    by: str
    url: str
    point: str


R = Source
refs = [
    R(
        "01",
        "Introducing Theta",
        "Knyazev et al. · Weight Space Labs research release, 8 Dec 2026",
        "https://weightspacelabs.ai/theta/",
        "Sections 2 and 5 describe the weight tokenizer, conditional VAE and evaluation. The 50,000-model map used Theta-1B. Its domain-neighbor result cannot establish policy identity. A small GPT-2 reconstruction also lost next-token performance.",
    ),
    R(
        "02",
        "Theta-3B checkpoint",
        "Weight Space Labs · official release, revision c77103ee",
        "https://huggingface.co/weightspacelabs/theta-3B/tree/c77103ee498173e4edc96278fc4fcf2957be4cb4",
        "This is the exact encoder and decoder release used here. The preprocessing assets contain the name-and-shape embedding table. Text generation and packet reassembly are outside its interface.",
    ),
    R(
        "03",
        "Embedding a new model",
        "Weight Space Labs · official embed notebook, commit c9470aa7",
        "https://github.com/weightspacelabs/theta/blob/c9470aa79ac184383f16e84f5997c61d884c8668/notebooks/embed.ipynb",
        "The example concatenates valid latent tokens and takes their mean. This motivates the pooled comparison. Ordered and row-centered alternatives are experiments in this lab.",
    ),
    R(
        "04",
        "Weight-space inference library",
        "Weight Space Labs · wsl-theta 1.0.2",
        "https://pypi.org/project/wsl-theta/1.0.2/",
        "The package implements tokenization, windowing, conditioning and reconstruction. The bundled lab uses local checkpoints, the posterior mean and unconditional decoding.",
    ),
    R(
        "05",
        "Towards Scalable and Versatile Weight Space Learning",
        "Schürholt, Mahoney & Borth · 2024",
        "https://arxiv.org/abs/2406.09997",
        "SANE treats weights as sequences and learns reusable representations. A downstream task still needs a target metric and evaluation data.",
    ),
    R(
        "06",
        "WeightCLIP",
        "Asefaw et al. · preprint, 2026",
        "https://arxiv.org/abs/2607.03551",
        "Dataset-to-model alignment is a real research direction. The reported vision model collections share an architecture within each collection. The work gives no evidence that arbitrary Internet bytes map to a unique LLM.",
    ),
    R(
        "07",
        "Git Re-Basin",
        "Ainsworth, Hayase & Srinivasa · ICLR 2023",
        "https://arxiv.org/abs/2209.04836",
        "Hidden-unit permutations can preserve a network function. This motivates the whole-model MLP permutation control. Permuting output codes while leaving their meanings fixed has a different effect.",
    ),
    R(
        "08",
        "Predicting Neural Network Accuracy from Weights",
        "Unterthiner et al. · 2020, revised 2021",
        "https://arxiv.org/abs/2002.11448",
        "Supervised predictors can estimate properties from weights in a defined model collection. Predicting an aggregate score does not recover every completion or authenticate a release.",
    ),
    R(
        "09",
        "Distilling the Knowledge in a Neural Network",
        "Hinton, Vinyals & Dean · 2015",
        "https://arxiv.org/abs/1503.02531",
        "Distillation motivates training a student from outputs. Here only the chosen queue crosses the boundary. The experiment uses hard-label imitation and has no teacher probabilities in its loss.",
    ),
    R(
        "10",
        "Fed3R",
        "Fanì, Caputo & Ciccone · NeurIPS workshop, 2023",
        "https://iris.polito.it/handle/11583/2990259",
        "Frozen features and a recursive ridge classifier support inexpensive updates. This lab uses the single-stream normal equations with centered one-hot targets. It does not use federated clients.",
    ),
    R(
        "11",
        "Model Equality Testing",
        "Gao, Liang & Guestrin · ICLR 2025",
        "https://arxiv.org/abs/2410.20247",
        "The authors formulate model comparison as a two-sample output-distribution test. For a stochastic service, compare repeated samples under fixed settings. Failure to reject equality cannot prove identical weights.",
    ),
    R(
        "12",
        "Behavioral Fingerprints for LLM Endpoint Stability and Identity",
        "Leshin et al. · preprint, 2026",
        "https://arxiv.org/abs/2603.19022",
        "An endpoint can remain available even as its output distribution changes. Tokenization, serving software, routing, precision and caching belong in an investigation of drift.",
    ),
    R(
        "13",
        "Auditing Model Substitution in LLM APIs",
        "Cai et al. · preprint, 2025",
        "https://arxiv.org/abs/2504.04715",
        "The analysis distinguishes software observations from a trustworthy execution guarantee. A cooperative process reporting its own state remains inside the trusted boundary.",
    ),
    R(
        "14",
        "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList",
        "Ribeiro et al. · ACL 2020",
        "https://aclanthology.org/2020.acl-main.442/",
        "Capability tests and controlled changes motivate disjoint intents, multiple phrasings, ambiguous requests and deliberate code changes. The shop examples were written for this experiment.",
    ),
    R(
        "15",
        "Similarity of Neural Network Representations Revisited",
        "Kornblith et al. · ICML 2019",
        "https://proceedings.mlr.press/v97/kornblith19a.html",
        "Linear centered kernel alignment compares the geometry of representations on shared examples. The prompt experiment also checks the actual decisions.",
    ),
    R(
        "16",
        "A Gentle Introduction to Conformal Prediction",
        "Angelopoulos & Bates · 2021, revised 2022",
        "https://arxiv.org/abs/2107.07511",
        "The calibration rule uses a finite-sample order statistic on intent groups. Designed differences across splits make coverage descriptive in this experiment.",
    ),
    R(
        "17",
        "Permutation p-values should never be zero",
        "Phipson & Smyth · 2010",
        "https://arxiv.org/abs/1603.05766",
        "The simulation uses the plus-one correction for random permutations. Its null is exchangeability under the specified shuffling rule.",
    ),
    R(
        "18",
        "Game-Theoretic Statistics and Safe Anytime-Valid Inference",
        "Ramdas, Grünwald, Vovk & Shafer · 2023",
        "https://arxiv.org/abs/2210.01948",
        "Nonnegative test supermartingales and Ville’s inequality motivate the sequential alert. Its nominal bound depends on a conditional error assumption that the data cannot verify.",
    ),
    R(
        "19",
        "TLS 1.3, Appendix E.3",
        "IETF · RFC 8446",
        "https://www.rfc-editor.org/rfc/rfc8446.html#appendix-E.3",
        "Encryption protects application content. Traffic analysis can still exploit timing and sizes. This experiment compares application body lengths and makes no claim of identical encrypted traces.",
    ),
    R(
        "20",
        "Digest Fields",
        "IETF · RFC 9530",
        "https://www.rfc-editor.org/rfc/rfc9530.html",
        "A digest is an integrity primitive. The receiver needs an independently trusted reference for authenticity. A hash supplied in the same untrusted transfer is insufficient.",
    ),
    R(
        "21",
        "HTTP Message Signatures",
        "IETF · RFC 9421",
        "https://www.rfc-editor.org/rfc/rfc9421.html",
        "An operator can sign selected message components and a content digest, with a policy for key trust and freshness. This is a deployment option. The lab uses local pins and TLS.",
    ),
    R(
        "22",
        "Remote attestation architecture",
        "IETF · RFC 9334",
        "https://www.rfc-editor.org/rfc/rfc9334.html",
        "Remote claims need a trusted verifier and a fresh link between measurements and a response.",
    ),
    R(
        "23",
        "Safetensors format",
        "Hugging Face · format specification",
        "https://github.com/huggingface/safetensors#format",
        "The header records named types, dimensions and data offsets. The receiver checks full files using a pinned layout. Canonical tensor digests are a local format defined in this project.",
    ),
    R(
        "24",
        "torch.export",
        "PyTorch 2.9 · export documentation",
        "https://docs.pytorch.org/docs/2.9/export.html",
        "Export provides a constrained tensor graph. The typed event record and the executable tensor graph play different roles.",
    ),
    R(
        "25",
        "torch.compile",
        "PyTorch 2.9 · compiler documentation",
        "https://docs.pytorch.org/docs/2.9/generated/torch.compile.html",
        "The lab compares eager and Inductor decisions for fixed-shape full graphs.",
    ),
    R(
        "26",
        "SmolLM3-3B",
        "Hugging Face · model card, revision a07cc9a0",
        "https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/a07cc9a04f16550a088caea529712d1d335b0ac1/README.md",
        "This is the language model behind the synthetic labeling service. The four-letter decision rule, prompt, precision and evaluation belong to the lab.",
    ),
    R(
        "27",
        "all-MiniLM-L6-v2",
        "Sentence Transformers · model card, revision 1110a243",
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md",
        "Mask-aware mean pooling and normalization yield 384 dimensions per request.",
    ),
    R(
        "28",
        "Qwen3-Embedding-0.6B",
        "Qwen team · model card, revision 97b0c614",
        "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/README.md",
        "The second independent test uses left padding and the normalized last token with a task instruction. It does not receive the labeling model’s prompt or hidden values.",
    ),
    R(
        "29",
        "Customer support training dataset",
        "Bitext Innovations · dataset card, revision 430d1a89",
        "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/blob/430d1a89bd93bd1fa23c16f29dd53e73f0087443/README.md",
        "The 26,872 hybrid synthetic pairs span 27 intents. Only instructions and intent groupings enter the two separate evaluation samples. Queue choices come from the local SmolLM3 service.",
    ),
    R(
        "30",
        "Community Data License Agreement, Sharing 1.0",
        "Linux Foundation · terms, sections 1.11 and 3.5",
        "https://cdla.dev/sharing-1-0/",
        "The lab distributes aggregate results. Reruns require the original licensed file separately.",
    ),
    R(
        "31",
        "Refining the weight reconstruction",
        "Weight Space Labs · official refine notebook, commit c9470aa7",
        "https://github.com/weightspacelabs/theta/blob/c9470aa79ac184383f16e84f5997c61d884c8668/notebooks/refine.ipynb",
        "The decoder stays fixed while Adam adjusts the latent tensor against the original weights. This additional information is available in the small-model experiment.",
    ),
    R(
        "32",
        "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation",
        "Ansel et al. · ASPLOS 2024, doi.org/10.1145/3620665.3640366",
        "https://pytorch.org/assets/pytorch2-2.pdf",
        "Graph capture and TorchInductor provide a real tensor compiler. We exported and compiled both the receiver update and a fixed-shape language model forward pass.",
    ),
    R(
        "33",
        "An LLM Compiler for Parallel Function Calling",
        "Kim et al. · ICML 2024",
        "https://arxiv.org/abs/2312.04511",
        "LLMCompiler plans and schedules function calls. This use of the word compiler concerns tools and dependencies. No external tool plans are needed to ingest our events.",
    ),
    R(
        "34",
        "Meta Large Language Model Compiler: Foundation Models of Compiler Optimization",
        "Cummins et al. · Meta AI, 2024",
        "https://arxiv.org/abs/2407.02524",
        "These models study code optimization using LLVM IR and assembly. They do not turn network messages into the parameter state of the service that emitted them.",
    ),
    R(
        "35",
        "HTTP/2, streams and message framing",
        "IETF · RFC 9113, sections 5 and 8.1, 2022",
        "https://www.rfc-editor.org/rfc/rfc9113.txt",
        "An application using HTTP/2 can have multiple in-flight requests on the same connection. Join messages by their proper stream and application identity.",
    ),
    R(
        "36",
        "HTTP/3, requests and responses",
        "IETF · RFC 9114, sections 4.1 and 6.1, 2022",
        "https://www.rfc-editor.org/rfc/rfc9114.txt",
        "HTTP/3 carries each request and response on a QUIC stream. Process the final reassembled application message. Only the simpler local HTTP/1.1 case was implemented here.",
    ),
    R(
        "37",
        "Reproducibility",
        "PyTorch 2.9 · randomness and deterministic algorithms",
        "https://docs.pytorch.org/docs/2.9/notes/randomness.html",
        "An identical seed cannot guarantee equal tensors across platforms and releases. A failed digest check on a new host needs a numerical investigation.",
    ),
    R(
        "38",
        "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks",
        "Bengio, Vinyals, Jaitly & Shazeer · NeurIPS 2015",
        "https://arxiv.org/abs/1506.03099",
        "True prefixes and self-generated prefixes give different sequence-prediction conditions. This motivates two evaluation modes. Our training used true prefixes throughout.",
    ),
    R(
        "39",
        "AOTInductor for exported PyTorch models",
        "PyTorch 2.9 · ahead-of-time compilation and loading",
        "https://docs.pytorch.org/docs/2.9/torch.compiler_aot_inductor.html",
        "The release packages a compiled graph as a .pt2 artifact. Our fresh builds run on CPU. An executable has a separate identity and trust requirement from its source tensors.",
    ),
    R(
        "40",
        "Feature Hashing for Large Scale Multitask Learning",
        "Weinberger et al. · ICML 2009, revised preprint 2010",
        "https://arxiv.org/abs/0902.2206",
        "Section 2 introduces signed hashing. We use a fixed feature map for short requests. Its BLAKE2b convention, dimensions and results are specific to this implementation.",
    ),
]

groups = [
    ("What Theta can measure", 0, 8),
    ("How to test behavior", 8, 18),
    ("Transport, trust and tools", 18, 25),
    ("Models, evaluation and refinement", 25, 31),
    ("Compiler choices, framing and sequence evaluation", 31, 38),
    ("Building and checking the receiver", 38, 40),
]

if __name__ == "__main__":
    out = [
        "# Research notes and sources",
        "",
        "The numbered notes explain what each source contributes. The measurements in this lab are original experiments. Source numbers in the report use the same index. A model card establishes provenance, and a research result holds within its own evaluation setup. Neither implies the measured outcomes here.",
        "",
    ]
    for title, a, b in groups:
        out.extend(["## " + title, ""])
        for r in refs[a:b]:
            out.extend([f"**[{r.key}] [{r.title}]({r.url})**", "", r.by, "", r.point, ""])
    (Path(__file__).resolve().parents[1] / "SOURCES.md").write_text("\n".join(out))
