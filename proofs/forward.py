"""Execute the actual receiver snapshots independently in NumPy.

No PyTorch, trainer, JavaScript, downloaded checkpoint or pickle loader.
Read published CPU results only after computing the new predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from verify import D, R, arrays, check, checkpoint, h, js, lines


def unpack(raw):
    """Decode a verified canonical bytelm-f32-v1 inference record."""
    tag = b"bytelm-f32-v1\0"
    check(raw.startswith(tag), "program")
    i = len(tag)
    weights = {}
    while i < len(raw):
        n = struct.unpack_from("<I", raw, i)[0]
        i += 4
        name = raw[i : i + n].decode("ascii")
        i += n
        rank = struct.unpack_from("<I", raw, i)[0]
        check(rank in (1, 2), "rank")
        i += 4
        shape = struct.unpack_from("<" + rank * "Q", raw, i)
        i += 8 * rank
        n = math.prod(shape)
        w = np.frombuffer(raw, dtype="<f4", count=n, offset=i).reshape(shape)
        i += 4 * n
        check(name.startswith("transformer."), "tensor name")
        weights[name.removeprefix("transformer.")] = w.astype(np.float64)
    check(i == len(raw) and sum(v.size for v in weights.values()) == 247680, "weights")
    return weights


def received(mode):
    path = {"byte": "base_128", "subject": "subject-receiver"}[mode]
    raw = checkpoint(D / "replay" / (path + ".safetensors"))
    check(raw == checkpoint(R / (mode + "-target.safetensors")), "direct receiver equality")
    check(h(raw) == js(mode + "-release")["sha256"], "receiver target digest")
    return unpack(raw)


def softmax(v):
    x = np.exp(v - v.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def forward(w, ids, positions=None):
    """One pre-norm causal layer. Optionally score only one position per row."""

    def norm(x, stem):
        v = x - x.mean(-1, keepdims=True)
        z = v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-5)
        return z * w[stem + ".weight"] + w[stem + ".bias"]

    def linear(x, stem):
        prefix = "h.0." + stem
        return (x @ w[prefix + ".weight"]) + w[prefix + ".bias"]

    b, n = ids.shape
    check(1 <= n <= 128, "context length")
    tokens = w["wte.weight"]
    x = tokens[ids] + w["wpe.weight"][:n]
    qkv = linear(norm(x, "h.0.ln_1"), "attn.c_attn")
    q, k, v = qkv.reshape(b, n, 3, 4, 32).transpose(2, 0, 3, 1, 4)
    time = np.arange(n)
    if positions is None:
        idx = time[None, :]
    else:
        idx = np.asarray(positions)[:, None]
        q = q[np.arange(b), :, positions, :][:, :, None, :]
        x = x[np.arange(b), positions][:, None, :]
    mask = time[None, None, None, :] <= idx[:, None, :, None]
    attention = (q @ k.swapaxes(-1, -2)) / math.sqrt(32)
    mixture = softmax(np.where(mask, attention, -np.inf)) @ v
    merged = mixture.swapaxes(1, 2).reshape(b, -1, 128)
    residual = x + linear(merged, "attn.c_proj")
    z = linear(norm(residual, "h.0.ln_2"), "mlp.c_fc")
    gelu = 0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z * z * z)))
    output = norm(residual + linear(gelu, "mlp.c_proj"), "ln_f")
    return output @ tokens.T


def requests(texts, extra=0):
    encoded = [v.encode("utf8") for v in texts]
    if any(not 1 <= len(s) <= 94 or set(s) & {0, 2, 10} for s in encoded):
        raise ValueError("Use 1–94 UTF-8 bytes with no NUL, STX or line feed")
    # Position of the final line feed. No answer is present.
    end = np.asarray([1 + len(s) for s in encoded])
    ids = np.zeros((len(encoded), int(end.max()) + 1 + extra), dtype=int)
    for i, b in enumerate(encoded):
        ids[i, : end[i] + 1] = [2, *b, 10]
    return ids, end


def generate(w, texts):
    """Choose 12 bytes greedily from the text alone. STOP=3 ends a response."""
    ids, end = requests(texts, extra=12)
    out = [bytearray() for _ in texts]
    done = set()
    for j in range(12):
        # The attention queries are different at different lengths. Keys
        # after each true end are masked, including all right-padding.
        logits = forward(w, ids[:, : int(end.max()) + j + 1], end + j)
        top = logits[:, 0, :].argmax(1)
        ids[np.arange(len(ids)), end + j + 1] = top
        for i, t in enumerate(top):
            if i in done:
                continue
            if t == 3:
                done.add(i)
            else:
                out[i].append(int(t))
    return [bytes(x).hex() for x in out]


def probe(text):
    w = received("byte")
    ids, end = requests([text])
    scores = forward(w, ids)[0]
    p = softmax(scores[end[0] - 1])
    code = int(scores[end[0], 65:69].argmax())
    answer = generate(received("subject"), [text])[0]
    return {
        "scope": "Two local 247,680-parameter receivers",
        "queue_model_next_bytes": [
            {"byte": int(i), "symbol": repr(bytes([i])), "probability": round(float(p[i]), 6)}
            for i in p.argsort()[-5:][::-1]
        ],
        "queue_if_ended": "ABCD"[code],
        "subject_model_prefix_hex": answer,
        "subject_model_prefix_repr": repr(bytes.fromhex(answer)),
    }


def measure():
    test = [row for row in lines("messages") if row["split"] == "test"]
    queue = received("byte")
    writing = received("subject")
    source = {r["rid"]: r["subject"].encode("utf8") for r in lines("subjects")}
    byte, route, completion, rollouts = [], [], [], []
    for offset in range(0, len(test), 12):
        group = test[offset : offset + 12]
        texts = [r["text"] for r in group]
        ids, end = requests(texts)
        y = forward(queue, ids)
        for j, e in enumerate(end):
            byte.extend(y[j, : e - 1].argmax(1))
            route.append(y[j, e, 65:69].argmax())
        # Greedy rollout never sees service answer prefixes.
        rollouts.extend(generate(writing, texts))
        ids, end = requests(texts, extra=32)
        lengths = []
        for j, row in enumerate(group):
            fragment = source[row["rid"]][:32]
            lengths.append(len(fragment))
            ids[j, end[j] + 1 : end[j] + len(fragment) + 1] = list(fragment)
        scores = forward(writing, ids)
        for j, length in enumerate(lengths):
            completion.extend(scores[j, end[j] : end[j] + length].argmax(1))

    stored = arrays("byte-decisions")
    preds = arrays("subject-predictions")
    text = js("subject-rollouts")["prefix_hex"]
    service = {v["feature_key"]: v["answer"] for v in lines("base")}
    truth = [service[row["rid"]] for row in test]

    def compare(a, b):
        check(len(a) == len(b), "decision count")
        return dict(matches=sum(int(i == j) for i, j in zip(a, b, strict=True)), total=len(a))

    return dict(
        implementation="NumPy float64, independent causal attention and GELU",
        vs_cpu_torch={
            "ticket_bytes": compare(byte, stored["base_128_byte"]),
            "queue_codes": compare(route, stored["base_128_letter"]),
            "subject_bytes_at_true_prefixes": compare(completion, preds["receiver_pred"]),
            "subject_greedy_prefixes": compare(rollouts, text["receiver"]),
        },
        vs_smollm3={
            "queue_codes": compare(route, truth),
            "subject_bytes_at_true_prefixes": compare(completion, preds["target"]),
            "subject_greedy_prefixes": compare(rollouts, text["service"]),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt", help="Run both small receivers on a single local synthetic request"
    )
    args = parser.parse_args()
    if args.prompt is not None:
        try:
            print(json.dumps(probe(args.prompt), indent=2))
        except ValueError as exc:
            parser.error(str(exc))
    else:
        result = measure()
        print(json.dumps(result, indent=2))
        for k, case in result["vs_cpu_torch"].items():
            check(case["matches"] == case["total"], "Different NumPy and PyTorch winners for " + k)
