"""Narrative and figures assembled directly from local measurements."""

import json
import os
import sys
from xml.sax.saxutils import escape

import numpy as np
from report_base import (
    OUT,
    ROOT,
    H,
    L,
    Paper,
    R,
    U,
    alpha,
    blue,
    body,
    cos,
    dark,
    fog,
    fwidth,
    ink,
    light,
    line,
    mute,
    pct,
    refs,
    rust,
    sub,
    teal,
    white,
)

lab = ROOT.parent
res = lab / "results"
data = lab / "data"


def read(key, folder=res):
    return json.loads((folder / f"{key}.json").read_text())


def load_np(key, folder=res):
    with np.load(folder / f"{key}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


OUT.mkdir(parents=True, exist_ok=True)
# Pin the document date to the research release unless the builder specifies one.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797206400")  # 2026-12-14 UTC
filename = OUT / "traffic-and-model-weights.pdf"
p = Paper(filename, 25)
release = read("byte-release")
obs = read("byte-observed")
r = read("receipts")
control = read("transfer")
behavior = read("behavior")
s = read("space")
heads = load_np("heads")
instructions = [json.loads(v) for v in (data / "messages.jsonl").read_text().splitlines()]
probes = [i for i, d in enumerate(instructions) if d["split"] == "test"]
x = load_np("features", data)["h"][probes].astype(float)
x = x / np.linalg.norm(x, axis=1, keepdims=True)
decisions = load_np("decisions")


def pair(a, b):
    return next(v for v in s["pairs"] if (v["left"], v["right"]) == (a, b))


def same(a, b):
    return int(((x @ heads[a].T).argmax(1) == (x @ heads[b].T).argmax(1)).sum())


def ratio(k, tot):
    return f"{k:,}/{tot:,}"


def slash(a, tag="matches"):
    return ratio(a[tag], a["n"])


def margin(t=0):
    return H - 57 - t


def yesno(v):
    return "Yes" if v else "No"


def signed(a, precision=1):
    return f"{a * 100:+.{precision}f}"


def ci(q):
    return f"{q[0] * 100:.1f} - {q[1] * 100:.1f}%"


def limits(v):
    return min(v), max(v)


def cover():
    p.start("Applied machine learning    /    Research report", None)
    p.txt(L, 91, "What network traffic reveals", 31.5, "Display", ink, limit=U)
    p.txt(L, 133, "about model weights", 31.5, "Display", ink)
    y = p.p(
        156, "A local HTTPS experiment with Theta-3B and SmolLM3-3B.", sz=13, lead=18.5, col=sub
    )
    p.rule(L, y + 18, R, y + 18)
    p.label(y + 35, "The answer depends on what crosses the network")
    y = p.p(
        y + 58,
        "<b>A complete model can form at a receiver</b> when both sides share an exact training recipe. Ordinary model replies also support a useful local predictor, but many different weights can produce those replies. A known checkpoint sent over HTTPS is a third case. Its identity can be verified directly.",
        sz=11.3,
        lead=17,
    )
    for label, text in [
        (
            "Exact formation",
            "A 247,680-parameter language model matched its reference digest at update 128. The next update changed the digest.",
        ),
        (
            "Behavioral prediction",
            "A local readout matched <b>182 of 192</b> new routing decisions with the labeling model’s own hidden features. An independent Qwen3 encoder matched <b>156</b> using request text and observed labels.",
        ),
        (
            "Artifact identity",
            "The receiver verified all <b>13,069,345,312 bytes</b> of the Theta-3B core checkpoint and separately checked the model state loaded for inference.",
        ),
    ]:
        y = p.row(y + 9, label, text, wd=135, sz=10.35, lead=15.3)
    y += 19
    p.rect(L, y, U, 164, dark)
    p.txt(L + 16, y + 25, "Why a close Theta embedding can mislead", 14, "Strong", white)
    A = heads["fit_ABCD"]
    B = heads["fit_BCDA"]
    cols = np.argsort(np.linalg.norm(A, axis=0))[-32:][::-1]
    vmax = float(np.max(np.abs(A[:, cols])))
    for i, (m, lab) in enumerate([(A, "Learned readout"), (B, "Rotated queue codes")]):
        x0 = L + 16 + i * 244
        p.txt(x0, y + 47, lab, 9.5, "Strong", "#D7F5ED")
        for row in range(4):
            p.txt(x0, y + 61 + row * 10, "ABCD"[row], 8, "Code", "#D7F5ED")
            for j, v in enumerate(m[row, cols]):
                p.rect(
                    x0 + 13 + j * 6.45,
                    y + 54 + row * 10,
                    5.8,
                    8.9,
                    alpha(
                        "#D9E4DA", "#08B597" if v >= 0 else "#F47539", min(1, abs(v) / vmax * 1.5)
                    ),
                )
    m = pair("fit_ABCD", "fit_BCDA")
    p.txt(L + 16, y + 116, f"Pooled Theta cosine  {m['mean']:.4f}", 12, "Strong", white)
    p.txt(L + 260, y + 116, f"Same decisions  {m['matches']}/192", 12, "Strong", white)
    p.p(
        y + 127,
        "The 32 strongest columns by norm are shown in the same order. Teal denotes positive values and orange negative. Rotating the rows changes every predicted queue.",
        x=L + 16,
        wd=U - 32,
        sz=8.55,
        lead=12.0,
        col="#D4EBE7",
    )
    y += 183
    y = p.p(
        y,
        "<b>Recommendation</b>  Place a local observer at the application boundary. Use hashes for exact identity, a replayable predictor for behavior and Theta for comparing compatible weight snapshots. Test the decisions that matter before acting on similarity.",
        sz=10.45,
        lead=15.5,
    )
    y = p.caption(
        y + 13,
        "The study used synthetic requests and public releases. No third-party traffic was intercepted.",
    )
    p.end(y)


def overview():
    y = p.start(
        "01    /    Design",
        "Start with the evidence",
        "A model can be delivered, recreated or imitated. Each process yields a different kind of evidence. The first engineering choice is where the observer sits.",
    )
    t = y
    for i, (a, b) in enumerate(
        [
            ("1   HTTPS", "Your service"),
            ("2   Validate", "Match the pair"),
            ("3   Compile", "Typed event"),
            ("4   Measure", "State or reply"),
        ]
    ):
        x0 = L + 132.5 * i
        p.rect(x0, t, 111.7, 49, light if i == 2 else fog)
        p.txt(x0 + 8, t + 19, a, 10.3, "Bold", teal if i == 2 else ink, limit=98)
        p.txt(x0 + 8, t + 36, b, 9.25, "Body", sub, limit=98)
        if i < 3:
            p.arrow(x0 + 115.3, t + 24, x0 + 128, t + 24, teal)
    y = p.caption(
        t + 56,
        "The observer uses a local copy after TLS and HTTP reassembly. Even one HTTP/2 or HTTP/3 connection can carry multiple streams [35] [36]. No code from a message runs.",
    )
    y = p.sec(y + 18, "What the observer can establish")
    y = p.table(
        y,
        ["Available evidence", "Action", "Justified result"],
        [
            (
                "Lengths or timing alone",
                "Leave identity unknown.",
                "No weight claim from these fields.",
            ),
            (
                "Approved request and reply",
                "Fit a student using text features.",
                "Estimated behavior on tested inputs.",
            ),
            (
                "Same frozen model and prompt",
                "Fit a new output layer in shared coordinates.",
                "A comparable local weight matrix and decisions.",
            ),
            (
                "Ordered data and known training program",
                "Replay the computation and check each state.",
                "An exact local match if all canonical bytes agree.",
            ),
            (
                "Verified model transfer",
                "Check files, tensor records and loaded runtime.",
                "A release receipt and a separate local execution check.",
            ),
        ],
        [149, 166, 194],
        left=(0, 1, 2),
        sz=9.45,
        lh=13.7,
        gap=6,
    )
    y = p.sec(y + 16, "Why message lengths can miss the change")
    y = p.p(
        y,
        "The same 896 requests were served twice over TLS 1.3 on loopback. Rotating every queue code changed all 896 answers. Every request and response body retained its original length, including the 45-byte replies. Those two lengths cannot distinguish the runs. We did not compare TLS record lengths or timings, which can reveal other traffic patterns [19].",
    )
    y = p.sec(y + 17, "Guide to the evidence")
    for label1, n1, label2, n2 in [
        ("Complete training replay", 3, "Weight-space comparisons", 9),
        ("Receipt and runtime checks", 5, "Change detection", 12),
        ("Compiler and data access", 6, "Identification limits", 13),
        ("Held-out behavior", 7, "Rejecting a false match", 14),
        ("Free-text generation", 15, "Deployment guidance", 16),
        ("Hand calculation", 17, "Native inference", 18),
        ("Reachability proof", 19, "Sharing service scores", 20),
        ("Local setup", 21, "Sources and links", 22),
    ]:
        for j, (title, num) in enumerate([(label1, n1), (label2, n2)]):
            x0 = L + j * 260
            p.txt(x0, y + 11, str(num).zfill(2), 9.4, "CodeB", teal)
            p.txt(x0 + 25, y + 11, title, 9.6, "Strong", body, limit=210)
            p.anchor(x0, y - 1, 235, 17, num)
        y += 17.5
    y = p.caption(
        y + 8,
        "Numbers in brackets open the primary sources. The lab includes raw result files, a test plan, model revisions, code and a source index. Follow-up studies are exploratory.",
    )
    p.end(y)


def replay():
    y = p.start(
        "02    /    Exact formation",
        "A complete model appeared once",
        "A release builder fixed a small language model and recorded its digest. A fresh learner saw the same ticket and answer pairs. It received the recipe and reference digest, with no access to the target parameters during training.",
    )
    y = p.label(y, "The last step into the target, and the first step out")
    stages = obs["base"]["sha256"]
    for j, step in enumerate([127, 128, 129]):
        x0 = L + 177 * j
        p.rect(x0, y, 155, 70, light if j == 1 else fog)
        p.txt(x0 + 11, y + 18, f"UPDATE {step}", 8.8, "Bold", teal if j == 1 else sub)
        p.txt(x0 + 11, y + 38, stages[step][:16] + "…", 10, "Code", ink)
        p.txt(
            x0 + 11,
            y + 57,
            "Exact match" if j == 1 else "Different state",
            10,
            "Strong",
            teal if j == 1 else rust,
        )
        if j < 2:
            p.arrow(x0 + 158, y + 35, x0 + 173, y + 35)
    y = p.caption(
        y + 78,
        "Digest prefixes are abbreviated for display. The observer compared all 256 bits at every step, including initialization. It checked 145 states per seed.",
    )
    y = p.sec(y + 16, "How the state formed")
    y = p.row(
        y,
        "1   Define the model",
        "One causal transformer block, four attention heads, width 128 and a tied 256-byte vocabulary. The 16 tensors contain 247,680 unique FP32 parameters. No pretrained text features enter this model.",
        139,
    )
    y = p.row(
        y,
        "2   Fix the computation",
        "Take 512 pairs in a specified order. Train on ticket bytes and the final answer byte, with twice the weight on the latter loss. Use AdamW, a 0.002 learning rate, batches of 32, seed 431 and one CPU thread.",
        139,
    )
    y = p.row(
        y,
        "3   Commit and replay",
        "The builder stopped at eight passes. The observer updated as each batch arrived over local HTTPS, cached the admitted examples and made eight further passes locally. It hashed each state in a fixed format.",
        139,
    )
    y = p.row(
        y,
        "4   Probe the match",
        "At the hit, a hook can run a new prefix on the reconstructed model. The reference and replay agreed on all 12,884 next-byte choices at the same held-out prefixes. Changing only the seed to 432 gave no digest hit.",
        139,
    )
    y = p.call(
        y + 15,
        "What this establishes",
        "The 512 examples contained information for training a learner. The shared program, initialization, order and arithmetic supplied the rest. Reconstructing this small target does not reveal SmolLM3 or Theta parameters.",
    )
    y = p.label(y + 16, "Committed target SHA-256  /  bytelm-f32-v1")
    p.txt(L, y + 11, release["sha256"], 9.5, "Code", ink)
    y = p.caption(
        y + 21,
        "The digest covers names, dimensions and little-endian weight bytes. It identifies inference weights. Optimizer state and the code itself require separate provenance.",
    )
    p.end(y)


def whole():
    b = read("byte-space")
    y = p.start(
        "03    /    The full small model",
        "How close is close enough?",
        "Theta-3B encoded every tensor of the small model into 1,548 valid tokens of 128 values each. Here every row is compared with the independently built release at step 128.",
    )
    rows = []
    for display, key in [
        ("Initialization", "base_000"),
        ("Step 16", "base_016"),
        ("Step 64", "base_064"),
        ("Step 112", "base_112"),
        ("Step 127", "base_127"),
        ("Step 128", "base_128"),
        ("Step 129", "base_129"),
        ("Step 144", "base_144"),
        ("Other seed, 128", "alternate_128"),
        ("Reordered units", "permuted"),
    ]:
        v = b[key]
        rows.append(
            [
                display,
                f"{v['mean']:.5f}",
                f"{v['ordered']:.5f}",
                f"{v['matching_bytes']:,}",
                str(v["matching_letters"]),
                f"{v['bpb']:.3f}",
            ]
        )
    y = p.table(
        y,
        ["Weight state", "Pooled", "Ordered", "Same bytes", "Same codes", "Bits/byte"],
        rows,
        [122, 68, 78, 86, 87, 68],
        accent=(5,),
        em=(5,),
        gap=4.1,
    )
    y = p.caption(
        y + 7,
        "Pooled and ordered are Theta cosines. Same bytes counts top predictions at 12,884 fixed prefixes. Same codes counts top choices among A-D at 192 ticket boundaries. Bits/byte is mean negative log likelihood in base 2 on the ticket text, excluding delimiters and answers. Lower is better.",
    )
    y = p.sec(y + 16, "Two tests distinguish representation from function")
    y = p.row(
        y,
        "A nearby state",
        "At step 127 the pooled cosine was 0.99962. The model still disagreed on 3,878 byte choices. One more optimizer update matched every parameter and every prediction.",
        119,
        9.95,
    )
    y = p.row(
        y,
        "A symmetry",
        "A consistent permutation of the 512 feed-forward units preserved all tested decisions even though the digest changed. The maximum logit difference was under 0.000004, consistent with rounding [7].",
        119,
        9.95,
    )
    y = p.sec(y + 13, "Does decoding preserve the behavior?")
    d = b["decoded"]
    tables = [
        ["Exact target", "1.0000", "12,884", "4.041", "72/192"],
        [
            "Theta decode",
            f"{d['raw_cosine']:.4f}",
            format(d["matching_bytes"], ","),
            f"{d['bpb']:.3f}",
            ratio(d["matches_teacher"], 192),
        ],
    ]
    f = read("refine")["refined"]
    tables.append(
        [
            "After 10 steps",
            f"{f['raw_cosine']:.4f}",
            format(f["matching_bytes"], ","),
            f"{f['bpb']:.3f}",
            ratio(f["matches_teacher"], 192),
        ]
    )
    y = p.table(
        y,
        ["Reconstruction", "Weight cosine", "Same bytes", "Bits/byte", "SmolLM3 codes"],
        tables,
        [123, 106, 86, 78, 116],
        gap=4.7,
    )
    y = p.p(
        y + 8,
        "Decoding began with a blank template. Ten Adam steps at 0.05 used the original weights and frozen decoder [31]. Despite similar bits per byte, the refined model differed on 1,967 choices. The final column compares with the separate labeling service. Neither reconstruction used test responses.",
        sz=9.6,
        lead=14.1,
    )
    p.end(y)


def transfer():
    y = p.start(
        "04    /    Model delivery",
        "Verifying a checkpoint in transit",
        "If the traffic actually carries a named checkpoint, identify it at the receiver. A pinned digest gives a decisive test without any learned similarity threshold.",
    )
    y = p.label(y, "Theta-3B  /  completed tensor ranges during the transfer")
    f = next(v for v in r["theta-3B"]["files"] if v["model_tensors"])
    x0 = L + 33
    x1 = R - 23
    y0 = y + 111
    y1 = y + 8

    def fx(v):
        return x0 + (x1 - x0) * v / f["size"]

    def fy(v):
        return y0 - (y0 - y1) * v / 253

    for j in [0, 64, 128, 192, 253]:
        p.rule(x0, fy(j), x1, fy(j), line, 0.48)
        p.txt(x0 - 7, fy(j) + 3, j, 8.3, "Body", sub, "right")
    prev = x0, y0
    for byte, count in f["progress"]:
        pt = fx(byte), fy(count)
        p.rule(*prev, pt[0], prev[1], teal, 1.45)
        p.rule(pt[0], prev[1], *pt, teal, 1.45)
        prev = pt
    for tick in [0, 2, 4, 6, 8, 10, 12]:
        p.txt(fx(tick * 1e9), y0 + 14, tick, 8.4, "Body", sub, "center")
    p.dot(x1, y1, 3.3, teal)
    p.txt(x1 - 11, y1 - 3, "253", 8.8, "Strong", teal, "right")
    p.txt((x0 + x1) / 2, y0 + 27, "Received bytes (decimal GB)", 8.6, "Strong", sub, "center")
    y = p.caption(
        y0 + 35,
        "The trace records completed tensor ranges every 128 MiB and at the last byte. A completed range is provisional until the whole file passes verification. The Theta core file arrived in 12,464 reads of up to 1 MiB.",
    )
    vals = []
    for tag, label in [
        ("theta-3B", "Theta-3B"),
        ("SmolLM3-3B", "SmolLM3-3B"),
        ("all-MiniLM-L6-v2", "MiniLM-L6"),
    ]:
        v = r[tag]
        a = [f for f in v["files"] if f["model_tensors"]]
        vals.append(
            [
                label,
                len(a),
                format(sum(j["size"] for j in a), ","),
                v["model_tensors"],
                v["verified_files"],
            ]
        )
    y = p.table(
        y + 14,
        ["Release", "Weight files", "Weight file bytes", "Tensors", "All assets"],
        vals,
        [125, 82, 132, 79, 91],
        gap=4.8,
    )
    y = p.caption(
        y + 7,
        "All assets counts the pinned files used in each run. The six Theta assets total 14,815,058,770 bytes including preprocessing. Its 253 tensors include buffers, so the stored element count differs from its 3,267,324,544 parameters.",
    )
    y = p.sec(y + 15, "Three separate checks")
    y = p.row(
        y,
        "1   File receipt",
        "A simulator served the pinned public files over local TLS. The observer checked sizes and SHA-256. A one-bit edit, truncation, added byte and unapproved alternate serialization all failed on a separate head fixture [20,23].".replace(
            "[20,23]", "[20] [23]"
        ),
        117,
        9.65,
        14.1,
    )
    y = p.row(
        y,
        "2   Tensor identity",
        "The receiver hashed each range from a trusted layout and built a sorted manifest of names, types, shapes and digests. A separately approved second serialization had the same canonical head hash.",
        117,
        9.65,
        14.1,
    )
    y = p.row(
        y,
        "3   Loaded state",
        "The local SmolLM3 and Theta processes each measured the stored tensors before and after inference. Both matched the receipt. An incorrect expected root was rejected. Repeating the Theta head encode and decode gave zero maximum differences.",
        117,
        9.65,
        14.1,
    )
    y = p.call(
        y + 12,
        "Trust boundary",
        "These are cooperative local measurements. A remote system would need independently trusted, fresh evidence that binds the measured program and weights to the request and result [21] [22].",
    )
    p.end(y)


def compiler():
    a = read("compiled")
    f = read("fullgraph")
    y = p.start(
        "05    /    Implementation",
        "Where the compiler sits",
        "The endpoint converts an exchange into typed data. A tensor compiler runs the learner [32]. Other uses of “LLM compiler” include tool scheduling [33] and code optimization [34].",
    )
    y = p.label(y, "One example from the controlled application")
    ticket = instructions[0]["text"]
    evt = json.loads((data / "base.jsonl").read_text().splitlines()[0])
    code = "ABCD"[evt["answer"]]
    y = p.block(
        y,
        [
            "POST /v1/queue    id = " + evt["feature_key"][:12] + "…",
            f'Ticket   "{ticket}"',
            f"Reply    queue = {code}",
            f'Event    (sequence=0, feature_key="{evt["feature_key"]}", answer={evt["answer"]})',
        ],
        8.85,
    )
    y = p.p(
        y + 9,
        "The client validates method, path, status, type, size, registered text, unique keys, matching IDs and queue membership. It rejects repeated IDs. The event retains a feature key and one of four answer codes. Test responses never enter a training update.",
        sz=10.0,
        lead=14.9,
    )
    y = p.sec(y + 15, "A deterministic readout from a stream")
    y = p.p(
        y,
        "Rows of X are unit feature vectors. Each row of Y is a one-hot reply minus 0.25 in every position. Ridge regression uses penalty 0.1. The recursive solution starts at P = 10 I and W = 0 [9] [10].",
        sz=10.1,
        lead=14.8,
    )
    y = p.block(
        y + 10,
        [
            "Batch       W = [solve(XXᵀ + 0.1 I, Y)]ᵀ X",
            "Update      q = P x        g = q / (1 + xᵀ q)",
            "                  W ← W + (y − W x) gᵀ        P ← P − g qᵀ",
            "Predict      choose the largest of the four values in W x",
        ],
        9.8,
        math=True,
    )
    y = p.caption(
        y + 6,
        "The formulas use column vectors x and y for one event. The solve and recursive updates run in FP64. Digest comparisons use the canonical FP32 head. The 2,048 by 2,048 inverse alone occupies 32 MiB.",
    )
    y = p.sec(y + 14, "What ran through an actual compiler")
    y = p.row(
        y,
        "Online learner",
        "The exported ATen update graph ran through Inductor for 512 HTTPS events [24] [25]. At all seven checkpoints, the online and batch FP32 hashes agreed. Across 1,344 predictions the compiled and batch implementations disagreed zero times.",
        121,
        9.7,
        14.05,
    )
    y = p.row(
        y,
        "Language model",
        f"The fixed-shape 3B forward graph contained {f['calls']:,} operator calls and 36 attention operations. Compiled and eager decisions agreed on 16 probes. Logits differed by up to 0.438. A further 12 live HTTPS requests with compiled inference matched the cached decisions.",
        121,
        9.7,
        14.05,
    )
    y = p.row(
        y,
        "Computation cost",
        f"The online update alone took {a['update_p50_ms']:.1f} ms at the median and {a['update_p95_ms']:.1f} ms at the 95th percentile. These local timings exclude feature generation, compilation and Theta. Keep the weight encoder outside the response path.",
        121,
        9.7,
        14.05,
    )
    y = p.caption(
        y + 12,
        "The service used a 36-layer BF16 SmolLM3 backbone and a four-row FP32 projection. Only A, B, C and D could be selected. Most replays reused recorded choices from local inference.",
    )
    p.end(y)


def quality():
    a = behavior["scores"]["test"]
    q = read("shift")["test"]["qwen"]
    y = p.start(
        "06    /    Behavioral imitation",
        "What 512 replies revealed",
        "The service assigned each ticket to billing, delivery, technical support or returns. We tested on 48 new intents with four phrasings each. The primary outcome was whether the local predictor chose the same letter as the service.",
    )
    y = p.label(y, "Agreement on 192 unseen requests  /  95% intent bootstrap intervals")
    cases = [
        ("Shared SmolLM3", a["shared"], teal),
        ("Qwen3 embedding", q, blue),
        ("MiniLM", a["independent"], blue),
        ("Character TF-IDF", a["lexical"], blue),
        ("Always D", a["mode"], mute),
        ("Shuffled replies", a["shuffle"], mute),
    ]
    x0 = L + 125
    x1 = R - 122

    def fx(v):
        return x0 + (x1 - x0) * v

    p.txt(R - 72, y + 9, "Matches", 8.5, "Strong", sub, "right")
    p.txt(R, y + 9, "Agreement", 8.5, "Strong", sub, "right")
    for k in [0, 0.25, 0.5, 0.75, 1.0]:
        p.rule(fx(k), y + 16, fx(k), y + 159, line, 0.6)
        p.txt(fx(k), y + 9, pct(k, 0), 8.25, "Body", sub, "center")
    for i, (lab, v, col) in enumerate(cases):
        yy = y + 28 + i * 24
        p.txt(L, yy + 3.3, lab, 9.6, "Strong" if i == 0 else "Body", ink)
        lo, hi = v.get("agreement_ci", v.get("ci"))
        p.rule(fx(lo), yy, fx(hi), yy, col, 1.4)
        for xx in [fx(lo), fx(hi)]:
            p.rule(xx, yy - 3.2, xx, yy + 3.2, col, 1)
        p.dot(fx(v["agreement"]), yy, 3.4, col)
        p.txt(R - 72, yy + 3.4, str(v["matches"]), 9.65, "Strong", body, "right")
        p.txt(R, yy + 3.4, pct(v["agreement"]), 9.65, "Bold" if i == 0 else "Body", ink, "right")
    y = p.caption(
        y + 171,
        "The interval resamples whole intents within each designed topic 20,000 times. It describes variation within this test mix. It does not account for new services, new label rules or the choice of training data.",
    )
    y = p.sec(y + 16, "The information available to the observer matters")
    y = p.row(
        y,
        "Shared features",
        "The observer had the same SmolLM3 backbone, tokenizer and exact prompt as the service. A cached 2,048-dimensional hidden state was available per input. The new head matched 182/192 choices (91.1 - 98.4% interval). This is privileged access [26].",
        114,
        9.95,
        14.7,
    )
    y = p.row(
        y,
        "Text and replies",
        "An observer without that access used an independent public encoder. MiniLM produced 384 features [27]. The follow-up Qwen3 embedding used 1,024 features and a generic task instruction [28]. Both learned only from the 512 hard reply labels.",
        114,
        9.95,
        14.7,
    )
    y = p.row(
        y,
        "Controls",
        "A fixed majority rule selected D from the training counts. Under 1,999 random permutations of four-phrase label blocks, the best fit matched 128 cases. None reached 182. The corrected permutation p-value is 0.0005 under this shuffle null [17].",
        114,
        9.95,
        14.7,
    )
    y = p.call(
        y + 14,
        "Imitating a decision can reproduce mistakes",
        "The service agreed with the intended topic on 149/192 tickets. The shared head agreed on 153 and MiniLM on 155. For a request to split an invoice across departments, the service chose returns and the shared head chose billing. Only one of these matched the authored topic.",
    )
    y = p.caption(
        y + 13,
        "The 896 requests covered 128 training intents, 32 separate reference intents, 48 test intents and 16 ambiguous intents. All four phrasings of an intent stayed together [14].",
    )
    p.end(y)


def external():
    a = read("external")["methods"]
    b = read("extra-holdout")
    c = b["all"]
    m = read("shift")["mixed"]
    y = p.start(
        "07    /    Distribution shift",
        "Do the results travel?",
        "We held the learners fixed on two disjoint samples of Bitext’s synthetic support requests [29] [30]. SmolLM3 produced the four-way answers locally.",
    )
    y = p.label(y, "Two external samples  /  agreement with the labeling service")
    rows = []
    for title, k, k0 in [
        ("Shared SmolLM3", "shared", "shared"),
        ("Qwen3 embedding", "qwen", None),
        ("MiniLM", "mini", "independent"),
        ("Always D", "fixed", "fixed_majority"),
    ]:
        d = a[k0]["all"] if k0 else None
        rows.append(
            [
                title,
                slash(d) if d else "Not run",
                pct(d["agreement"]) if d else "-",
                slash(c[k]),
                pct(c[k]["agreement"]),
                pct(c[k]["macro_recall"]),
            ]
        )
    y = p.table(
        y,
        ["Predictor", "Set 1", "Rate 1", "Set 2", "Rate 2", "Macro 2"],
        rows,
        [139, 75, 68, 81, 67, 79],
        accent=(0,),
        gap=5.4,
    )
    y = p.caption(
        y + 7,
        "Set 1 sampled 16 instructions per intent, Set 2 another 32 from each of the same 27 intents. Macro 2 averages recall over the four output codes, giving equal weight to rare and frequent codes. Both samples share one underlying source.",
    )
    y = p.sec(y + 14, "Why the baseline is competitive")
    y = p.p(
        y,
        "The service chose D on 519 of 864 new requests. Always choosing D was right 60.1% of the time but had zero recall on A, B and C. Qwen3’s 61.9% overall agreement gave it just 16 extra hits. Its macro recall was 52.9%, compared with 25.0% for always D.",
    )
    y = p.p(
        y + 8,
        "The paired advantage over always D was 1.9 percentage points for Qwen3, with a 95% interval from -16.0 to +20.7 points. The shared model’s advantage was 30.3 points, with an interval from +17.6 to +44.1. These intervals resample 27 intent groups and describe substantial heterogeneity.",
        sz=10.1,
        lead=14.9,
    )
    y = p.sec(y + 15, "Where a strong aggregate score hides errors")
    mat = np.asarray(c["shared"]["matrix"])
    rows = []
    for i, label in enumerate(["A   Billing", "B   Delivery", "C   Technical", "D   Returns"]):
        rows.append([label, *[int(j) for j in mat[i]], pct(mat[i, i] / mat[i].sum())])
    y = p.table(
        y,
        ["Service code", "Predict A", "Predict B", "Predict C", "Predict D", "Recall"],
        rows,
        [129, 78, 78, 78, 78, 68],
        gap=4.0,
    )
    y = p.caption(
        y + 6,
        "Shared SmolLM3, Set 2. Only 23 of 41 technical decisions were reproduced. The 90.4% overall agreement is weighted toward the frequent D responses.",
    )
    y = p.call(
        y + 14,
        "Check ambiguity and abstain when evidence is weak",
        f"On 64 designed mixed requests, the shared predictor matched {m['shared']['matches']}, Qwen3 matched {m['qwen']['matches']}, MiniLM matched {m['mini']['matches']}, and always D matched {m['fixed']['matches']}. These requests had multiple plausible topics. The metric measures the observed service choice only.",
        warning=True,
    )
    y = p.caption(
        y + 10,
        "Qwen3 was added after the first sample. Its task instruction and fitting rule were fixed before scoring the second. No external prompt or answer was used for adaptation.",
    )
    p.end(y)


def readout():
    y = p.start(
        "08    /    Weight space",
        "What Theta measures",
        "Theta-3B is a transformer autoencoder for neural weights [1] [2]. Here it processes a real parameter matrix formed at the receiver. It has no direct input for HTTP packets.",
    )
    y = p.label(y, "One head through the official encoder")
    xs = [L, L + 135, L + 270, L + 405]
    for i, (a, b) in enumerate(
        [
            ("4 × 2,048", "Head weights"),
            ("32 × 256", "Valid input"),
            ("32 × 128", "Latent tokens"),
            ("128", "Mean vector"),
        ]
    ):
        xx = xs[i]
        p.rect(xx, y, 104, 46, light if i == 2 else fog)
        p.txt(xx + 52, y + 20, a, 12, "Strong", teal if i == 2 else ink, "center")
        p.txt(xx + 52, y + 36, b, 8.6, "Body", sub, "center")
        if i < 3:
            p.arrow(xx + 110, y + 24, xx + 129, y + 24)
    y = p.p(
        y + 59,
        "The four rows are eight 256-weight tokens each. The released pipeline pads the window to 2,048 tokens and uses the published name-and-shape embedding for <b>score.weight</b>. We kept the 32 valid posterior means only. The official pooling example averages them [3] [4]. Ordered cosine instead compares all 4,096 aligned latent coordinates.",
        sz=10,
        lead=14.75,
    )
    y = p.sec(y + 13, "Can cosine predict whether the decisions agree?")
    settings = [
        ("Service vs learned head", "native_ABCD", "fit_ABCD"),
        ("Service vs common offset", "native_ABCD", "native_shifted"),
        ("Service vs doubled rows", "native_ABCD", "native_scaled"),
        ("Service vs rotated rows", "native_ABCD", "native_BCDA"),
        ("Learned vs rotated rows", "fit_ABCD", "fit_BCDA"),
        ("Learned vs reference", "fit_ABCD", "ref_ABCD"),
        ("Learned vs rotated reference", "fit_ABCD", "ref_BCDA"),
    ]
    table = []
    for label, left, right in settings:
        m = pair(left, right)
        table.append(
            [label, cos(m["raw"]), cos(m["mean"]), cos(m["ordered"]), ratio(m["matches"], 192)]
        )
    y = p.table(
        y,
        ["Compared readouts", "Weights", "Pooled", "Ordered", "Same codes"],
        table,
        [191, 71, 74, 77, 96],
        accent=(4,),
        gap=4.25,
    )
    y = p.caption(
        y + 6,
        "All seven pairs have different hashes. The reference head was fitted separately on 128 other prompts. The service matrix consists of its four original output rows. Only these rows of the large model went through Theta.",
    )
    y = p.p(
        y + 13,
        "For the learned head, a larger pooled score preferred the rotated reference (0.869) to the correct reference (0.864). Their agreements were 4/192 and 184/192. This is a ranking reversal, so a single threshold cannot reliably describe the policy.",
        sz=10.15,
        lead=15.1,
    )
    y = p.call(
        y + 13,
        "What to retain",
        "Store the full token order, tensor identity, row labels, padding mask and model revision. Mean pooling is a search feature. It can hide which row now controls a particular answer.",
        sz=9.65,
        lead=13.9,
    )
    y = p.sec(y + 14, "Reconstruction is a separate test")
    a = s["decode"]["native_ABCD"]
    b = s["decode"]["fit_ABCD"]
    y = p.p(
        y,
        f"Decoding the original service rows gave a weight cosine of {a['cosine']:.3f} and retained {a['compared_to_input']}/192 decisions. Decoding the learned head retained {b['compared_to_input']}/192 of its own decisions. The latter also matched {b['compared_to_service']}/192 service replies. The two comparisons have different reference outputs.",
        sz=10.0,
        lead=14.6,
    )
    d = read("text-space")
    y = p.caption(
        y + 11,
        f"The decoded MiniLM and Qwen3 heads retained {d['mini']['decoded_matches']}/192 and {d['qwen']['decoded_matches']}/192 of their own choices. Their coordinates differ from SmolLM3’s.",
    )
    p.end(y)


def catalog():
    y = p.start(
        "09    /    Reference matching",
        "Searching a known policy catalog",
        "If a service must use one of 24 known queue permutations, can a learned head retrieve the correct rule? Only the output mapping changes. The backbone stays fixed.",
    )
    y = p.sec(y, "What the comparison means")
    y = p.p(
        y,
        "The queries are 24 row permutations of the fitted 512-pair head. One catalog permutes a second head trained on 128 disjoint reference pairs. The other permutes the four native SmolLM3 output rows. Each query selects the highest cosine in each catalog. No new label or unknown policy is allowed here.",
    )
    y = p.p(
        y + 8,
        "We scored both the mapping selected and the choices it would make on 192 new requests. The references are dependent variants of one task. A perfect score describes this particular catalog. It provides no estimate of an open-world false-match rate.",
        sz=10.0,
        lead=14.8,
    )
    y = p.label(y + 15, "Top selection and resulting agreement  /  24 possible mappings")
    methods = [
        ("Mean Theta", "mean"),
        ("Ordered Theta", "ordered"),
        ("Centered Theta", "contrast"),
        ("Raw weights", "raw"),
        ("Centered weights", "raw_contrast"),
        ("Score profiles", "profile"),
    ]
    libs = s["library"]
    rows = []
    for title, k in methods:
        a, b = libs["ref"][k], libs["native"][k]
        rows.append(
            [
                title,
                ratio(a["correct"], 24),
                pct(a["behavior"]),
                ratio(b["correct"], 24),
                pct(b["behavior"]),
            ]
        )
    y = p.table(
        y,
        ["Similarity", "Ref. hits", "Ref. behavior", "Native hits", "Native behavior"],
        rows,
        [130, 79, 97, 87, 116],
        gap=4.15,
        accent=(5,),
    )
    y = p.caption(
        y + 6,
        "Ref. uses the separate 128-pair head. Native uses the service’s actual output rows. Behavior compares the selected candidate to the service under the intended mapping. Even a correct reference mapping inherits that head’s own errors.",
    )
    y = p.sec(y + 15, "How to interpret the ranking")
    reference_lib = libs["ref"]
    y = p.p(
        y,
        f"The reference catalog returned the correct rule for {reference_lib['mean']['correct']}/24 pooled queries and {reference_lib['ordered']['correct']}/24 ordered queries. Direct weights and score profiles both reached 24/24. For the native catalog, the median gap between the two largest raw cosines was only {libs['native']['raw']['median_margin']:.3f}, versus {libs['native']['profile']['median_margin']:.3f} for scores.",
        sz=10.05,
        lead=14.8,
    )
    y = p.p(
        y + 9,
        "The centered methods subtract a four-row average at each aligned position. Score profiles compare centered model scores on the 128 reference inputs. These inputs helped fit the reference head, so the independent evidence is the held-out behavior. The methods require aligned labels and either aligned weights or a common input set.",
        sz=10.0,
        lead=14.7,
    )
    q = s["shuffled_stress"]
    y = p.call(
        y + 15,
        "Unknown policies need a rejection option",
        f"We also fitted 24 label-shuffled heads. Of the 24 known queries, {q['mean']['known_above_max_null']} had a pooled match above the strongest shuffled match. For ordered Theta the count was {q['ordered']['known_above_max_null']}. This is a stress test. Select thresholds on independent versions, negative examples and traffic mixes before deployment.",
        warning=True,
    )
    y = p.caption(
        y + 12,
        "A future study could use paired training traces and checkpoints to predict weight embeddings [5] [6] [8]. Test on unseen model families against direct behavioral retrieval.",
    )
    p.end(y)


def trajectory():
    y = p.start(
        "10    /    Learning curves",
        "How many events are enough?",
        "We refitted the same head at seven checkpoints for 64 permutations of the training stream. Every point uses the same 192 test decisions. The variation shows sensitivity to which requests arrived first.",
    )
    y = p.label(y, "Service agreement  /  median and 5th to 95th percentiles across orders")
    a = behavior["order_summary"]
    n = [v["n"] for v in a]
    x0 = L + 34
    x1 = R - 18
    t = y + 23
    b = t + 127

    def xx(j):
        return x0 + (x1 - x0) * j / (len(n) - 1)

    def yy(v):
        return b - (b - t) * (v - 0.30) / 0.70

    for g in [0.4, 0.6, 0.8, 1]:
        p.rule(x0, yy(g), x1, yy(g), line, 0.55)
        p.txt(x0 - 8, yy(g) + 2.8, pct(g, 0), 8.1, "Body", sub, "right")
    for j, k in enumerate(n):
        p.txt(xx(j), b + 14, k, 8.7, "Body", body, "center")
    for i, (m, col, name) in enumerate(
        [("shared", teal, "Shared SmolLM3"), ("independent", blue, "MiniLM")]
    ):
        a0 = L + 33 + 146 * i
        p.rule(a0, y + 4, a0 + 17, y + 4, col, 2.0)
        if i == 0:
            p.dot(a0 + 8.5, y + 4, 2.55, col)
        else:
            p.rect(a0 + 6, y + 1.5, 5, 5, col)
        p.txt(a0 + 24, y + 7, name, 8.8, "Strong", body)
        prev = None
        for j, q in enumerate(a):
            v = q[m]
            u = xx(j) + (i - 0.5) * 6
            h = yy(v["median"])
            if prev:
                p.rule(*prev, u, h, col, 1.6)
            p.rule(u, yy(v["p05"]), u, yy(v["p95"]), alpha(col, white, 0.37), 1.1)
            for r0 in ["p05", "p95"]:
                p.rule(u - 2.9, yy(v[r0]), u + 2.9, yy(v[r0]), alpha(col, white, 0.37), 0.9)
            if i == 0:
                p.dot(u, h, 3, col)
            else:
                p.rect(u - 2.65, h - 2.65, 5.3, 5.3, col)
            prev = (u, h)
    p.txt(
        (x0 + x1) / 2,
        b + 29,
        "Pairs observed (each step doubles the sample)",
        8.7,
        "Strong",
        sub,
        "center",
    )
    y = p.caption(
        b + 38,
        "Sample order matters most early on. At 8 pairs the shared learner ranged from 28.1% to 90.1% across all orders. At 64 pairs its middle 90% spanned 88.6% to 96.4%. All orders converge to the same complete training set.",
    )
    y = p.sec(y + 15, "One trajectory relative to the final learned head")
    val = []
    for k in n:
        code = f"s0_{k}_ABCD"
        v = s["comparisons"][code]
        c = v["fit_ABCD"]
        val.append(
            [
                k,
                cos(c["mean"]),
                cos(c["ordered"]),
                cos(c["raw"]),
                ratio(same(code, "fit_ABCD"), 192),
                ratio(v["agreement"], 192),
            ]
        )
    y = p.table(
        y,
        ["Pairs", "Pooled", "Ordered", "Weights", "Final decisions", "Service replies"],
        val,
        [58, 67, 73, 79, 116, 116],
        gap=4.05,
        accent=(6,),
    )
    y = p.caption(
        y + 6,
        "Cosines and final decisions compare a checkpoint to the readout fitted on all 512 pairs. The last column uses the original service as the reference. Only the last row matches the final learned digest. No row matches the service readout digest.",
    )
    d = s["matched"]["native"]
    n = d["mean"]["num_orders"]
    y = p.p(
        y + 13,
        f"Against the service head, pooled Theta ranked the original above the swap, rotation and shuffle in {d['mean']['target_beats_all']}/{n} distinct prefix sets. Ordered Theta did so in {d['ordered']['target_beats_all']}/{n} and score profiles in {d['profile']['target_beats_all']}/{n}. Sets overlap across four orders.",
        sz=10.0,
        lead=14.5,
    )
    y = p.call(
        y + 14,
        "A practical stopping rule",
        "Set a decision-quality target on fresh, representative probes and specify an abstention policy. Extra requests can make the local weights more stable while changing which test decisions are wrong. There is no universal sample count.",
    )
    p.end(y)


def monitor():
    z = read("stratified")
    forecasts = read("forecast")["summary"]
    y = p.start(
        "11    /    Change over time",
        "When the service changes",
        "At request 257 the simulated service began returning B, C, D and A in place of A, B, C and D. The forecaster saw the current input and earlier replies. It received no switch signal.",
    )
    y = p.label(y, "Next-reply matches  /  median over 32 orders")
    rows = []
    for name, tag in [("Shared", "shared"), ("MiniLM", "independent")]:
        for method in ["cumulative", "recent"]:
            aa, bb = [
                next(
                    r
                    for r in forecasts
                    if r["setting"] == sett and r["method"] == method and r["basis"] == tag
                )
                for sett in ("stationary", "switch")
            ]
            rows.append(
                [
                    name,
                    "All past pairs" if method == "cumulative" else "Last 64 pairs",
                    pct(aa["later"]["median"]),
                    pct(bb["transition"]["median"]),
                    pct(bb["later"]["median"]),
                ]
            )
    y = p.table(
        y,
        ["Features", "Lookback", "No switch", "First 64 new", "Last 192 new"],
        rows,
        [98, 118, 85, 103, 105],
        left=(0, 1),
        gap=5.3,
        accent=(1,),
    )
    y = p.caption(
        y + 7,
        "No switch uses the last 192 replies in an unchanged stream. These sequential tests can revisit related phrasings. They differ from the separate 192-request evaluation on new intents.",
    )
    y = p.p(
        y + 10,
        "After 64 new replies, the latest 64-pair head matched 182/192 held-out rotated choices in the first order. The cumulative head matched 10. With stable labels, longer memory usually helped. A rolling window trades stability for speed of adaptation.",
    )
    y = p.sec(y + 16, "An alert can miss changes that affect one queue")
    y = p.p(
        y,
        "A fixed reference learned from 128 separate requests. The first monitor counted mismatches in aggregate. A follow-up mixed that test with one per predicted queue. The table compares both on the same 256 new orderings of the original tickets, using shared features.",
        sz=10.0,
        lead=14.7,
    )
    vals = []
    for name, k in [
        ("No change", "fixed"),
        ("All codes rotated", "rename_all"),
        ("Only A and B swapped", "swap_AB"),
        ("New prompt, raw codes", "prompt_codes"),
        ("New prompt, aligned meanings", "prompt_departments"),
    ]:
        a, b = (z["runs"]["shared"][k][mode] for mode in ["aggregate", "mixture"])
        vals.append(
            [
                name,
                ratio(a["later"], 256),
                ratio(b["later"], 256),
                f"{b['lag_quantiles'][1]:.0f} replies" if b["lag_quantiles"] else "-",
            ]
        )
    y = p.table(
        y + 12,
        ["Scenario", "Aggregate", "Mixture", "Median delay"],
        vals,
        [212, 94, 88, 115],
        gap=4.05,
        accent=(2,),
    )
    y = p.caption(
        y + 7,
        "Counts are first crossings after event 256. No shared-feature run crossed earlier. The final row aligns label meanings after the prompt change and still has real disagreements. Missing that change is a limitation.",
    )
    y = p.call(
        y + 14,
        "A trigger for review, with explicit assumptions",
        "For a horizon of 512, the monitor averages evidence over possible start times. Active evidence triples on a mistake and divides by three on a match. The mixture gives half its weight to the global process and one eighth to each queue. It triggers at 100. A 1% bound holds only under a conditional error ceiling of 25% for every active bet [18].",
        warning=True,
        sz=9.65,
        lead=14.15,
    )
    y = p.caption(
        y + 11,
        "No such bound is established for a real service. MiniLM’s empirical error for predicted A was 37.2%. In one of 256 stationary orderings its mixed monitor crossed early. The replay counts are descriptive.",
    )
    p.end(y)


def limits_page():
    setup = read("prompt")["test"]
    y = p.start(
        "12    /    Identifiability",
        "Why the inverse has many answers",
        "The same replies can come from different weights. The same weights can also lead to different replies. Both statements can be checked in this experiment.",
    )
    y = p.sec(y, "Even full four-way probabilities are insufficient", "1")
    y = p.p(
        y,
        "Let the readout have four weight rows. Add the same vector v to each. All four scores change by the same amount on every input, which cancels in the softmax. This holds for any v, so an entire family of weight sets produces identical probabilities.",
    )
    y = p.block(
        y + 9,
        ["W′ = W + 1 vᵀ       W′x = Wx + (vᵀx) 1       softmax(W′x) = softmax(Wx)"],
        10.5,
        math=True,
    )
    y = p.p(
        y + 9,
        "Our shifted head had a different digest and raw cosine 0.700. The largest measured probability difference was below 0.00000003. Doubling all rows preserved every top choice while changing some probabilities by as much as 0.246. The definition of behavior matters.",
        sz=10,
        lead=14.7,
    )
    y = p.sec(y + 17, "A finite stream leaves unobserved directions", "2")
    y = p.p(
        y,
        "The 512 by 2,048 training feature matrix had rank 512, leaving 1,536 directions per output row that cannot be measured from those examples. Any update whose rows live in that null space preserves the training scores. This remains true if every score is known.",
    )
    y = p.table(
        y + 12,
        ["Null-space intervention", "Training", "Reference", "Test", "Mixed"],
        [
            ("Inputs", 512, 128, 192, 64),
            ("Largest score change", "2.34 × 10<super>-15</super>", "0.0952", "0.0839", "0.0739"),
            ("Changed top choices", 0, 17, 24, 9),
        ],
        [176, 97, 83, 76, 77],
        gap=4.8,
    )
    y = p.caption(
        y + 7,
        "This random perturbation had three times the native readout norm. Scores use normalized inputs. The training value is rounded up. Page 19 constructs a separate, deliberate change using all test inputs.",
    )
    y = p.p(
        y + 10,
        "With fixed known queries, 512 four-way labels convey at most 1,024 bits about the unknown system. That leaves room to choose among a few known candidates. A deterministic recipe can also supply a large amount of prior information.",
        sz=10,
        lead=14.8,
    )
    y = p.sec(y + 15, "An unchanged model can change its behavior", "3")
    y = p.p(
        y,
        f"Keeping SmolLM3 weights fixed, we changed the queue definitions in the system prompt. This changed {setup['changed']}/192 letters. Even after undoing the intended rotation, 45 tickets changed department. The mean hidden-state cosine was {setup['mean_input_cosine']:.3f} and linear CKA was {setup['linear_cka']:.3f} [15].",
    )
    y = p.call(
        y + 15,
        "Treat effective service behavior as a separate quantity",
        "A prompt, adapter, retrieval source, sampler, tool invocation, precision setting or router can change an answer. Output tests can detect some differences without revealing their cause. Identifying a remote process needs evidence from that process [11] [12] [13].",
        sz=9.9,
        lead=14.6,
    )
    p.end(y)


def paired():
    y = p.start(
        "13    /    Rejecting a false match",
        "When the right rule is missing",
        "A nearest-neighbor search always returns something. A separate paired check can reject every candidate when the observer also knows the original replies on those same requests.",
    )
    y = p.sec(y, "Eliminate any contradicted mapping")
    y = p.p(
        y,
        "Suppose a test environment replays a registered suite against a baseline and a candidate service. The only permitted change is a fixed permutation of the four queue letters. Begin with all 24 mappings. After a pair (a, b), keep only rules that turn a into b. Three distinct baseline letters uniquely determine a consistent permutation, since the last output is forced.",
    )
    y = p.label(y + 14, "First six pairs from the new system prompt")
    rows = []
    sys.path.insert(0, str(lab / "src"))
    from catalog import Consistency, alternate, inputs, order_train, run

    _, x0, yy, splits = inputs(data)
    changed = alternate(data, instructions)
    rule = Consistency()
    for j, i in enumerate(order_train(splits["train"], 0)[:6]):
        rule.observe(yy[i], changed[i])
        left = rule.remaining
        rows.append(
            [
                j + 1,
                "ABCD"[yy[i]],
                "ABCD"[changed[i]],
                len(left),
                left[0] if len(left) == 1 else "Ambiguous" if len(left) > 1 else "Reject all",
            ]
        )
    y = p.table(
        y,
        ["Event", "Baseline", "New reply", "Rules left", "Conclusion"],
        rows,
        [70, 92, 101, 110, 136],
        gap=4.1,
        accent=(2,),
        em=(2, 5),
    )
    y = p.caption(
        y + 7,
        "BCDA means A becomes B, B becomes C, C becomes D and D becomes A. The sixth answer contradicts the fifth for the same original letter. No single permutation explains both.",
    )
    y = p.sec(y + 15, "Early uniqueness can be temporary")
    trial = read("paired-catalog")["summary"]
    details = []
    for k, caption in [
        ("BCDA", "Pure rotation"),
        ("prompt", "Revised prompt"),
        ("switch", "Rotation from event 257"),
        ("shuffled", "Shuffled replies"),
    ]:
        v = trial[k]
        details.append(
            [
                caption,
                ratio(v["ever_unique"], 256),
                ratio(v["unique_at_size"][0], 256),
                ratio(v["rejected"], 256),
                int(v["rejected_quantiles"][1]) if v["rejected"] else "—",
            ]
        )
    y = p.table(
        y,
        ["Service", "Ever unique", "Unique at 8", "Rejected", "Median event"],
        details,
        [155, 89, 92, 77, 96],
        gap=4.15,
    )
    y = p.caption(
        y + 6,
        "We reordered the same 512 requests 256 ways. Rejected means no rule survived by event 512. The last column gives the median event at which all rules were ruled out, conditional on rejection.",
    )
    verification = run(kind="BCDA", n=512, https=False)["held_out_matches"]
    assert (
        verification["paired_original_shared"] == 180
        and verification["paired_original_qwen"] == 150
    )
    y = p.p(
        y + 12,
        "The pure rotation became unique after a median of four matched pairs. The known rule still needs a predictor for new inputs. Applying it to a head fitted on 128 separate examples matched 180/192 new replies with shared features and 150/192 with Qwen3 text features.",
        sz=10.0,
        lead=14.7,
    )
    y = p.call(
        y + 14,
        "Scope of the check",
        "The paired test assumes exact baseline answers, fixed prompts and deterministic outputs. A single exception is enough to reject a noiseless rule. These assumptions will fail on many live services. A compatible rule establishes consistency only within the declared family.",
        warning=True,
        sz=9.8,
        lead=14.1,
    )
    p.end(y)


def generative():
    y = p.start(
        "14    /    Free-text follow-up",
        "Does the learner reproduce writing?",
        "We removed the four-letter answer restriction. The same local SmolLM3 model now wrote an email subject for a support request. The receiver learned from request text and the returned text alone.",
    )
    y = p.sec(y, "A second language model trained from the stream")
    y = p.p(
        y,
        "SmolLM3 used greedy decoding over its full vocabulary, stopping at the end token or after 12 new model tokens. A new 247,680-parameter transformer learned to predict up to 32 UTF-8 reply bytes and a stop byte given each ticket. We fixed 512 pairs and 12 passes of 16 batches, then tested on 192 held-out tickets. No SmolLM3 feature vectors entered the training loss.",
        sz=10,
        lead=14.7,
    )
    f = read("subject-evaluation")
    v = f["results"]
    n = f["n_bytes"]
    metadata = read("subject-model", data)
    checks = read("subject-observed")
    assert checks["base"]["exact"] == [192] and checks["changed"]["exact"] == []
    assert (
        v["receiver"]["matching_release_bytes"] == n and v["receiver"]["to_release"]["exact"] == 192
    )
    y = p.call(
        y + 13,
        "A second exact replay",
        "The receiver matched the small release at update 192. All its fixed-context predictions and 192 greedy prefixes matched that release. Changing a single byte of the first reply and reusing that altered record each pass eliminated every digest match.",
        sz=9.9,
        lead=14.35,
    )
    y = p.sec(y + 16, "Two tests of behavior on the same requests")
    lines = []
    for name, k in [
        ("Receiver", "receiver"),
        ("One byte changed", "changed"),
        ("Theta reconstruction", "decoded"),
        ("Mismatched request", "wrong_request"),
        ("Response n-gram", "ngram"),
        ("Nearest Qwen3 ticket", "nearest"),
    ]:
        obj = v[k]
        a = obj["to_service"]
        b = obj["to_release"]
        lines.append(
            [
                name,
                pct(obj["matching_bytes"] / n) if k != "nearest" else "—",
                f"{obj['bpb']:.3f}" if k != "nearest" else "—",
                ratio(a["exact"], 192),
                ratio(b["exact"], 192),
            ]
        )
    y = p.table(
        y,
        ["Predictor", "Top byte", "Bits/byte", "Service text", "Release text"],
        lines,
        [163, 82, 75, 94, 95],
        gap=4.15,
        accent=(0,),
        em=(0,),
    )
    y = p.caption(
        y + 6,
        "Top byte and bits/byte use the true SmolLM3 answer prefix at every step and exclude the stop marker. The last columns require the first 12 bytes to match in independent greedy continuations, respecting earlier stops [38]. Service is SmolLM3. Release is the small target.",
    )
    y = p.p(
        y + 12,
        f"Given the true prefix, the receiver matched {v['receiver']['matching_bytes']:,} of {n:,} next bytes. A simple n-gram matched {v['ngram']['matching_bytes']:,}. In free generation, {v['receiver']['to_service']['exact']} of the receiver’s 192 continuations matched SmolLM3 through the first 12 bytes. The service produced {f['unique_prefixes']} distinct test prefixes.",
        sz=10.05,
        lead=14.8,
    )
    y = p.p(
        y + 8,
        f"Theta encoded all 16 tensors and decoded against a blank template. Its weight cosine to the small release was {v['decoded']['raw_cosine']:.4f}. It preserved {v['decoded']['matching_release_bytes']:,} of the release’s {n:,} fixed-context byte choices and {v['decoded']['to_release']['exact']} of its 192 independent continuations.",
        sz=10.05,
        lead=14.8,
    )
    y = p.caption(
        y + 11,
        "The mismatched control cyclically shifted the conditioning requests by 48 positions. The character baseline used up to four prior answer bytes. The nearest-neighbor baseline copied the answer of the most similar training request, using a separate Qwen3 embedding. It supplies no probabilities.",
    )
    y = p.caption(
        y + 8,
        f"Of 704 generated answers, {metadata['truncated_at_limit']} reached the 12-token cap without an end token. The learner capped {f['training_longer_than_limit']} training and {f['test_longer_than_limit']} test answers at 32 bytes. Exact prefix agreement does not measure topical relevance or writing quality.",
    )
    p.end(y)


def deployment():
    y = p.start(
        "15    /    Implementation guidance",
        "A practical service design",
        "Start with a cooperating endpoint and a declared task. A background worker can estimate behavior without adding a weight encoder to the request’s critical path.",
    )
    y = p.sec(y, "Build a small evidence record")
    y = p.row(
        y,
        "Admit",
        "Accept only approved events from your own client or gateway after TLS. Join final responses to requests, deduplicate retries and order by a declared sequence. With incomplete or unpaired records, report insufficient evidence.",
        100,
        9.85,
        14.5,
    )
    y = p.row(
        y,
        "Minimize",
        "Use purpose-specific random IDs. Derive features locally. Keep inputs and embeddings private, control access and expire both. The demo’s content-based IDs are only for the synthetic fixture. Keep credentials out of logs.",
        100,
        9.85,
        14.5,
    )
    y = p.row(
        y,
        "Compute",
        "Forecast before reading the answer. Record errors by task and class, then update the student. Store a checkpoint on an approved cadence or a review signal. An exact-match requirement needs checks at every relevant state.",
        100,
        9.85,
        14.5,
    )
    y = p.row(
        y,
        "Compare",
        "Check the digest and reject incomplete transfers. Fix tensor names, layout, dtype and labels before comparing weights, scores or ordered Theta tokens.",
        100,
        9.85,
        14.5,
    )
    y = p.row(
        y,
        "Decide",
        "Keep model identity, service agreement and uncertainty as separate fields. A mismatch calls for evaluation. It does not identify the cause. A match to a local student says nothing about which remote model ran.",
        100,
        9.85,
        14.5,
    )
    y = p.label(y + 13, "Example of an honest status record for the 512-event fit")
    y = p.block(
        y,
        [
            "candidate = learned head    |  matches service readout = false",
            "scope = held-out routing    |  same choices = 182 / 192",
        ],
        8.7,
    )
    y = p.sec(y + 13, "Two ways to qualify the prediction")
    y = p.p(
        y,
        "<b>Both heads available.</b> Center each score vector and fit a positive scale on the reference split. If the original gap between the best two scores exceeds twice the largest aligned score discrepancy on that input, its top choice is preserved. This certified 111/192 probes with no false certificates. It requires both score vectors.",
        sz=9.95,
        lead=14.4,
    )
    y = p.p(
        y + 9,
        "<b>Only replies available.</b> Calibrate sets of possible labels on separate intents [16]. MiniLM gave one label on just 30/192 requests and matched 25 of those. All other predictions required abstention. The designed splits do not support a formal coverage guarantee.",
        sz=9.95,
        lead=14.4,
    )
    y = p.call(
        y + 15,
        "Moving from a simulation to open-ended generation",
        "Choose an outcome such as tool selection, valid JSON or task success. Sample repeatedly at fixed settings. Hold out topic groups and compare distributions with uncertainty [11]. Test prompt changes, decoding changes and a hidden negative control separately.",
    )
    p.end(y)


def hand_proof():
    doc = lab / "examples" / "three-events"
    target = json.loads((doc / "target.json").read_text())
    y = p.start(
        "16    /    Constructive proof",
        "A target you can check by hand",
        "Three messages are enough to show how a receiver can reach a specific matrix, discover it immediately and then move away. The example is fully specified in examples/three-events.",
    )
    y = p.sec(y, "Two features, two classes and a fixed objective")
    y = p.p(
        y,
        "Let the two feature vectors be the coordinate axes. The ordered classes are assist and dispatch. Give the observed class a target of +1/2 and the other class −1/2. Use ridge penalty one, no bias and initialization at zero. The received examples are as follows.",
        sz=10.05,
        lead=14.7,
    )
    y = p.table(
        y + 10,
        ["Event", "Input", "Observed reply", "Centered target"],
        [
            ["1", "(1, 0)", "assist", "(+1/2, −1/2)"],
            ["2", "(0, 1)", "dispatch", "(−1/2, +1/2)"],
            ["3", "(1, 0)", "assist", "(+1/2, −1/2)"],
        ],
        [80, 108, 164, 157],
        left=(0, 1, 2, 3),
        gap=4.2,
        accent=(1,),
    )
    y = p.p(
        y + 11,
        "The two columns can be solved independently. Each observed axis receives its column’s sum of centered targets divided by the number of observations on that axis plus one. The extra one comes from the penalty. This is the unique solution of the normal equations on page 6.",
        sz=10.05,
        lead=14.6,
    )
    y = p.block(
        y + 10,
        [
            "At event 2     W = (( 1/4, −1/4), (−1/4,  1/4))",
            "At event 3     W = (( 1/3, −1/4), (−1/3,  1/4))",
        ],
        10.0,
    )
    y = p.p(
        y + 10,
        "Choose the first matrix as the target. The initial state and first update lack its second column. The last update changes the first. The only match is at event 2. The canonical record includes both the feature schema and all four FP32 values.",
        sz=10.05,
        lead=14.6,
    )
    y = p.block(y + 9, [target["sha256"]], 9.45)
    y = p.caption(
        y + 8,
        "How rare is that hit? With three independent fair labels on the same inputs, two of eight streams reach the target. Only the first two replies matter. The third always moves away. The chance here is 1/4, regardless of the hash length.",
    )
    y = p.sec(y + 14, "A behavioral test at the instant of the match")
    y = p.p(
        y,
        "Probe with the unit vector in the direction (4, 5). Multiplying both scores by the positive square root of 41 leaves the winning class unchanged. At the hit, the scaled scores are −1/4 and +1/4. After the last event they are +1/12 and −1/12. The answer changes from <b>dispatch</b> to <b>assist</b> despite a weight cosine of 0.989949.",
        sz=10.0,
        lead=14.65,
    )
    y = p.call(
        y + 13,
        "A sufficient stability test",
        "If every score changes by at most d, the leading score can drop by d and the runner-up can rise by d. A winning margin greater than 2d therefore preserves the choice. Failing the inequality leaves the result unresolved. Compare the actual choices.",
        sz=9.9,
        lead=14.2,
    )
    y = p.caption(
        y + 9,
        "Run python -I proofs/exact.py for the rational calculation. The package’s compare command checks the margin using exact differences of the computed binary64 scores. PROOFS.md contains the general derivation.",
    )
    p.end(y)


def live_build():
    audit = read("numpy-forward")
    local = read("text-replay-numpy")
    extra = read("subject-audit")
    one, two = read("aot-queue"), read("aot-subject")
    y = p.start(
        "17    /    Implementation checks",
        "From matched weights to live replies",
        "The repository includes the received checkpoints and a build that runs their inference code inside a local HTTPS handler. These additional checks were made after the initial study.",
    )
    y = p.sec(y, "Native CPU execution")
    y = p.p(
        y,
        "After verifying the received tensors, the builder exports the complete one-block transformer and compiles it ahead of time using PyTorch AOTInductor [39]. Each package takes one 128-position sequence and emits 256 logits at each position. Both were reloaded before testing. Each registered POST triggered live computation.",
        sz=10.05,
        lead=14.7,
    )
    y = p.table(
        y + 11,
        ["Task", "Live replies", "Same as receiver", "Same as SmolLM3"],
        [
            [
                name,
                str(rec["requests"]),
                ratio(rec["matching_receiver"], rec["requests"]),
                ratio(rec["matching_smollm3"], rec["requests"]),
            ]
            for name, rec in [("Queue choice", one), ("12-byte prefix", two)]
        ],
        [130, 103, 134, 142],
        gap=5.6,
    )
    y = p.caption(
        y + 7,
        "The server was bound to loopback. Stored predictions were read by the evaluator after the last response. The native packages contain executable code specific to the build host. The repository ships their source and measurements.",
    )
    y = p.p(
        y + 8,
        "At updates 128 and 192, on_match.py ran Theta-3B on the live weights, then built each executable. Both 1,548-token embeddings were byte-identical to their references. The controls triggered zero builds. All 676 training state hashes matched the earlier runs.",
        sz=9.95,
        lead=14.1,
    )
    y = p.sec(y + 10, "Recomputing behavior independently")
    stats = audit["vs_cpu_torch"]
    y = p.p(
        y,
        f"A separate NumPy implementation checked all canonical bytes against the target. Using double precision, it reproduced all {stats['ticket_bytes']['matches']:,} ticket-byte choices, {stats['subject_bytes_at_true_prefixes']['matches']:,} subject-byte choices, 192 routes and 192 free continuations from PyTorch.",
        sz=10.05,
        lead=14.7,
    )
    y = p.p(
        y + 8,
        "JavaScript reproduced both releases on the tested cases. One byte winner in the initial Theta reconstruction differed from PyTorch due to a near tie.",
        sz=10.05,
        lead=14.7,
    )
    y = p.sec(y + 14, "Two low-cost comparisons")
    y = p.row(
        y,
        "Text only",
        f"The packaged feature map hashes words and byte substrings into 1,024 coordinates [40]. Without any downloaded encoder, it matched {local['matches']['512']}/192 SmolLM3 queue choices. Both update implementations reached the separately computed local matrix at event 512.",
        84,
        9.9,
        14.4,
    )
    y = p.row(
        y,
        "Fixed prefix",
        f"Only {extra['test_prefix_seen_in_training']} test prefixes had appeared in training. Repeating the most frequent training prefix matched {extra['modal_prefix_test_hits']} of 192 service answers. The small generator matched zero. This strict measure can reward a formulaic opening even if it ignores the request.",
        84,
        9.9,
        14.4,
    )
    y = p.call(
        y + 11,
        "What the receiver learned",
        "The correct request reduced the small generator’s loss by 0.149 bits per byte compared with a shifted request. A paired resampling of the 48 test intents gave a central 95% range of 0.051–0.255. That suggests some use of the input despite the poor free generation. These are exploratory results for synthetic requests.",
        sz=9.8,
        lead=14.25,
    )
    p.end(y)


def span_proof():
    z = read("subspace")
    cert, alt, proj = z["certificate"], z["witness"], z["projection"]
    y = p.start(
        "18    /    Identification proof",
        "Which weights can actually form?",
        "For these measured SmolLM3 features, the original service readout is outside the set reachable by the ridge learner in exact arithmetic. We can prove it for every possible assignment of training labels.",
    )
    y = p.sec(y, "A reachability test on the actual data")
    y = p.p(
        y,
        "Every fitted output row is a linear combination of the 512 training vectors. This follows from the dual ridge formula on page 6. The differences between rows lie in that same span, even for repeated inputs or a shorter prefix. Rescaling a feature to unit length preserves its direction.",
        sz=10.05,
        lead=14.6,
    )
    y = p.p(
        y + 9,
        "Stack the 512 training vectors, three native row differences (A−D, B−D and C−D), then 192 test vectors. Keep the first 707 coordinates. Multiply by the power of two below to represent the stored values exactly as integers. Compute the determinant modulo a prime.",
        sz=10.05,
        lead=14.6,
    )
    y = p.block(
        y + 11,
        [
            f"Rows = 512 + 3 + 192 = {cert['initial_columns']}      Columns = {cert['initial_columns']}",
            f"Integer scale = 2^{cert['scale_power']}             det mod {cert['prime']} = {cert['determinant_mod_prime']}",
        ],
        9.7,
    )
    y = p.p(
        y + 11,
        "A zero determinant would give residue zero. The nonzero result proves all 707 rows are independent. No native difference is in the training span. Even allowing a common shift of the output rows and a nonzero overall scale cannot produce a match. We check actual FP32 computations separately.",
        sz=10.05,
        lead=14.5,
    )
    y = p.sec(y + 14, "The same 512 decisions can support opposite predictions")
    y = p.p(
        y,
        "The 704 input vectors alone are also independent. A linear map can assign them any chosen scores. We kept the original training scores and rotated the four scores at each test input. One fixed 4 × 2,048 matrix solves those equations. Rounding it to FP32 preserved every intended winner.",
        sz=10.05,
        lead=14.5,
    )
    y = p.table(
        y + 11,
        ["Readout", "Training matches", "Test matches", "Information used"],
        [
            ["Native service", "512/512", "192/192", "Original rows"],
            [
                "Projection",
                ratio(proj["projected_train_agreement"], 512),
                ratio(proj["projected_test_agreement"], 192),
                "Rows and train inputs",
            ],
            [
                "Counterexample",
                ratio(alt["training_agreement"], 512),
                ratio(alt["test_agreement"], 192),
                "Rows and all inputs",
            ],
        ],
        [124, 102, 92, 191],
        gap=4.8,
        left=(0, 3),
        accent=(2,),
    )
    y = p.caption(
        y + 7,
        "The checker evaluates the rounded counterexample and original readout with exact integer dot products. Both have unique winners. The largest training score difference after rounding was below 0.00000057.",
    )
    y = p.call(
        y + 13,
        "The projection uses privileged information",
        f"Projecting the centered native readout onto the training span leaves {pct(proj['centered_relative_residual'])} of its norm outside that span. The projection still agrees on 191 test tickets. Both constructed readouts use the service weights. They demonstrate ambiguity and are excluded from the prediction benchmarks.",
        sz=9.8,
        lead=14.2,
    )
    y = p.caption(
        y + 10,
        "Run python proofs/subspace.py to check the determinant and the fixed FP32 counterexample. PROOFS.md gives the construction and its precise assumptions. These statements concern the recorded feature table and four-way readout.",
    )
    p.end(y)


def score_study():
    record = read("cooperative")
    arms = record["arms"]
    rec = record["theta"]
    encoding = load_np("cooperative-theta")["z"].astype(float)
    native = load_np("latents")["native_ABCD"].astype(float)

    def sim(a, b):
        return float(a.ravel() @ b.ravel() / np.linalg.norm(a) / np.linalg.norm(b))

    pooled = sim(encoding.mean(0), native.mean(0))
    ordered = sim(encoding, native)
    assert record["exact_target_bytes"] and arms["scores"]["hit_steps"] == [512]
    y = p.start(
        "19    /    Cooperative follow-up",
        "What if the service shares scores?",
        "In this additional experiment a local service intentionally returned four routing scores with each response. Every learner already had the original hidden feature vectors. This is a privileged setting.",
    )
    y = p.sec(y, "Define a target that can form")
    y = p.p(
        y,
        "For each training input we subtracted the mean of its four scores. We chose the smallest readout by Frobenius norm that exactly fits these centered scores in real arithmetic. All 512 training rows are independent, so there is one such minimum. This target represents the part of the centered readout visible in the training span, subject to score rounding.",
        sz=10.05,
        lead=14.6,
    )
    y = p.p(
        y + 9,
        "A batch solver registered the target before the HTTPS replay. A second implementation processed one response at a time. It removed directions already covered by earlier inputs and corrected the scores along the remaining direction. This preserved earlier scores up to numerical precision.",
        sz=10.05,
        lead=14.6,
    )
    y = p.sec(y + 15, "Hold the fitting rule and feature access fixed")
    lines = []
    for name, key in [
        ("Four scores", "scores"),
        ("Winner only", "winner"),
        ("Doubled scores", "doubled"),
    ]:
        values = arms[key]["counts"]
        lines.append(
            [
                name,
                "512" if arms[key]["hit_steps"] else "None",
                *[
                    ratio(values[part]["matches"], values[part]["total"])
                    for part in ["train", "reference", "test", "mixed"]
                ],
            ]
        )
    y = p.table(
        y,
        ["Input", "Target hit", "Train", "Reference", "Test", "Mixed"],
        lines,
        [130, 81, 75, 82, 74, 67],
        gap=5.2,
        accent=(0,),
        em=(0,),
    )
    y = p.caption(
        y + 7,
        "Each count measures agreement with the original SmolLM3 decision. The label-only comparison on this page uses interpolation on raw features. The main label-only result of 182/192 on page 7 uses a ridge penalty and normalized features.",
    )
    y = p.p(
        y + 12,
        "The four-score fit matched the registered matrix byte for byte at response 512 after 513 state checks. Doubling every centered score doubled every fitted weight and left all winning classes unchanged. Both heads differed from the native service readout.",
        sz=10.05,
        lead=14.6,
    )
    y = p.sec(y + 15, "Test the learned model before and after Theta")
    y = p.p(
        y,
        f"Despite 191 matching choices on 192 new inputs, its cosine to the native output rows was only {pooled:.3f} for mean Theta tokens and {ordered:.3f} for ordered tokens. We next asked Theta-3B to reconstruct the new 4 × 2,048 readout using a zero-valued template.",
        sz=10.05,
        lead=14.6,
    )
    y = p.call(
        y + 12,
        "Behavior of the reconstruction",
        f"The decoded weights reproduced {rec['matching_input']} of the learned head’s 192 choices and {rec['matching_service']} of the original service’s 192 answers. The receiver can use an exact local match to choose an executable state. Any reconstruction needs its own behavioral test.",
        sz=9.8,
        lead=14.2,
    )
    y = p.caption(
        y + 10,
        "Run python src/cooperative.py --out runs/scores with the replay dependencies. The optional --theta flag takes a verified model directory. The measurements, independent QR check and derivation are in the repository.",
    )
    p.end(y)


def runbook():
    y = p.start(
        "20    /    Reproduction",
        "Run the experiment locally",
        "Start in the repository root. The README covers the reusable compiler. REPRODUCE.md gives the full research procedure and dataset links.",
    )
    y = p.sec(y, "Quick replay with no model download")
    y = p.block(
        y,
        [
            "python -m venv .venv",
            "source .venv/bin/activate",
            "python -m pip install -r requirements-replay.txt",
            "make demo proofs",
            "python demo.py --events 512 --https",
            "python demo.py --basis qwen --stream rotate --https",
            "python recognize.py --fixture BCDA",
        ],
        9.25,
    )
    y = p.caption(
        y + 6,
        "Use Python 3.12, a POSIX shell and Make. This run uses stored features and replies, a temporary loopback certificate and cached Theta values after a digest check.",
    )
    y = p.sec(y + 15, "Complete small-model replay and compiled learner")
    y = p.block(
        y,
        [
            "python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1",
            "python -m pip install -r requirements.txt",
            "make compile native",
            "python scripts/on_match.py --task queue --out runs/live",
            'python watch.py --prefix "Where is my order"',
            "python watch.py --different-seed",
            "python reproduce.py --out rerun --compile --whole",
            "python -m unittest discover -s tests -v",
        ],
        8.75,
    )
    y = p.caption(
        y + 7,
        "Use a supported C++ toolchain. Numerical differences across hosts can change hashes [37].",
    )
    y = p.sec(y + 14, "Optional rebuild from the published checkpoints")
    y = p.block(
        y,
        [
            "python models.py ./models --download",
            "python reproduce.py --full --models ./models --out fresh",
        ],
        9.35,
    )
    y = p.p(
        y + 10,
        "The four downloads total 22.3 GB. Allow several CPU hours for Theta. To run both external checks, add <b>--bitext /path/to/file.csv</b>. See REPRODUCE.md.",
        sz=9.9,
        lead=14.6,
    )
    a = read("theta")
    tm = [v["encode"] for v in a["seconds"].values()]
    y = p.call(
        y + 14,
        "What the archive actually measures",
        f"Theta-3B processed {a['unique']} unique shared-feature heads for {a['checkpoints']} named cases. Median encoding time was {np.median(tm):.1f} seconds per padded window with four CPU threads and varying concurrent load. We also encoded the independent heads.",
        sz=9.8,
        lead=14.6,
    )
    y = p.caption(
        y + 10,
        "Theta processed both small models in full and only the four-row head from SmolLM3. The archive excludes the large releases and raw Bitext examples.",
    )
    p.end(y)


def sources(title, a, b, short):
    y = p.start("Appendix    /    Source notes", title, short)
    total = b - a
    sizes = [(9.35, 12.8), (9.15, 12.45), (9.0, 12.0), (8.9, 11.65), (8.7, 11.25)]
    for sz, lh in sizes:
        heights = []
        for ref in refs[a:b]:
            q, h = p.para(escape(ref.point), U - 32, sz, lh)
            heights.append(32 + h)
        gap = (H - 61 - y - sum(heights)) / total
        if gap >= 4.5:
            break
    if gap < 2:
        p.warn.append(("sources dense", p.n, gap))
    gap = min(gap, 13)
    for ref, hh in zip(refs[a:b], heights, strict=True):
        p.rule(L, y, R, y, line, 0.55)
        p.txt(L, y + 14, ref.key, 8.8, "CodeB", teal)
        t = ref.title
        ht = min(10.2, (U - 45) / fwidth(t, "Strong", 1))
        p.txt(L + 32, y + 14, t, ht, "Strong", teal, limit=U - 35)
        p.url(L + 30, y + 2, U - 30, 16, ref.url)
        p.txt(L + 32, y + 26, ref.by, 8.2, "Body", mute, limit=U - 34)
        p.p(y + 30, escape(ref.point), x=L + 32, wd=U - 32, sz=sz, lead=lh, col=body)
        y += hh + gap
    p.end(y - gap)


def refs1():
    sources(
        "Weight space and learning",
        0,
        10,
        "Select a title to open the paper, release or repository. These sources motivate the methods. The measured results belong to this experiment.",
    )


def refs2():
    sources(
        "Behavior, uncertainty and transport",
        10,
        20,
        "A behavioral discrepancy, statistical evidence of change and a verified artifact answer different questions. The sources below describe those boundaries.",
    )


def refs3():
    sources(
        "Standards, software and models",
        20,
        30,
        "The lab records model revisions and file hashes. The service and compact language model were built for this study.",
    )


def refs4():
    sources(
        "Implementation details",
        30,
        40,
        "The studies of compiler design address different problems. The protocol specifications explain where to obtain complete events. The final sources cover evaluation, compilation and text features.",
    )


def assemble():
    for fn in [
        cover,
        overview,
        replay,
        whole,
        transfer,
        compiler,
        quality,
        external,
        readout,
        catalog,
        trajectory,
        monitor,
        limits_page,
        paired,
        generative,
        deployment,
        hand_proof,
        live_build,
        span_proof,
        score_study,
        runbook,
        refs1,
        refs2,
        refs3,
        refs4,
    ]:
        fn()
    p.save()
    if p.warn:
        raise RuntimeError("Check page geometry")


if __name__ == "__main__":
    assemble()
