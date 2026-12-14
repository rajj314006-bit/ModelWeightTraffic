"""Compile short free-text responses into a separate complete causal model.

The reference is a new release of the small learner. Neither this digest nor
its ability to predict the response bytes implies that SmolLM3 was recovered.
See WHOLE-MODEL-PLAN.md for the design and src/generate_subjects.py for the
separate, full-vocabulary source service.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from build_byte import training_rows
from byte_model import (
    BATCH,
    POSITIONS,
    SEED,
    Trainer,
    fingerprint,
    from_file,
    manifest,
    save_checkpoint,
    settings,
)
from byte_space import flatten
from evaluate import cosine, npz, savejson
from fit import ROOT, normalize
from messages import messages
from traffic import SUBJECT_PATH, body_request, compact, loopback, parse, request

BYTE_LIMIT = 32
GENERATE = 12
PASSES = 12
TARGET_STEP = PASSES * 512 // BATCH
STOP = 3
NGRAM = 4
CONTEXT = POSITIONS


@dataclass(frozen=True, slots=True)
class SubjectEvent:
    sequence: int
    feature_key: str
    response_prefix: bytes


def encode_subject(text):
    b = text.encode("utf8")
    if any(v in b for v in (0, 2, STOP)):
        raise ValueError("reserved byte in subject")
    # This is a byte-level experiment. Keep the exact bytes even when the
    # final retained byte is part of a multi-byte Unicode character.
    return b[:BYTE_LIMIT]


class SubjectCompiler:
    def __init__(self, rows):
        self.registry = {r["rid"]: r["text"] for r in rows}
        self.seen = set()

    def lower(self, method, path, status, mime, q, r):
        if (method, path, status, mime) != ("POST", SUBJECT_PATH, 200, "application/json"):
            raise ValueError("HTTP envelope")
        rid = body_request(q, self.registry)
        out = parse(r, {"id", "subject"})
        if out["id"] != rid or rid in self.seen:
            raise ValueError("unmatched subject")
        b = encode_subject(out["subject"])
        v = SubjectEvent(len(self.seen), rid, b)
        self.seen.add(rid)
        return v


def service(data):
    raw = (data / "subjects.jsonl").read_bytes()
    m = json.loads((data / "subject-model.json").read_text())
    if hashlib.sha256(raw).hexdigest() != m["sha256"]:
        raise ValueError("source fixture digest")
    rec = [json.loads(v) for v in raw.splitlines()]
    ids = [r["rid"] for r in messages() if r["split"] in {"train", "test"}]
    if len(set(ids)) != 704 or [r["rid"] for r in rec] != ids:
        raise ValueError("source order")
    return {r["rid"]: r["subject"] for r in rec}


def change_one_byte(text):
    a = text.encode("utf8")
    # Choose a different valid byte while preserving length and all others.
    for i in range(min(BYTE_LIMIT, len(a))):
        for alt in [65, 66, 129, 130, 131]:
            if a[i] == alt:
                continue
            try:
                result = (a[:i] + bytes([alt]) + a[i + 1 :]).decode("utf8")
            except UnicodeDecodeError:
                continue
            return result
    raise ValueError("need a nonempty first response")


def replay(rows, answers, consume, *, https=True):
    parser = SubjectCompiler(rows)
    session = (
        loopback(rows, answers, timeout=120, endpoint=SUBJECT_PATH)
        if https
        else contextlib.nullcontext(None)
    )
    sizes = []
    with session as conn:
        for row in rows:
            rid = row["rid"]
            q = request(row)
            if conn is not None:
                conn.request(
                    "POST", SUBJECT_PATH, body=q, headers={"Content-Type": "application/json"}
                )
                response = conn.getresponse()
                status = response.status
                mime = response.getheader("Content-Type")
                r = response.read(1025)
            else:
                status = 200
                mime = "application/json"
                r = compact(dict(id=rid, subject=answers[rid]))
            evt = parser.lower("POST", SUBJECT_PATH, status, mime, q, r)
            consume(evt)
            sizes.append(len(r))
    return sizes


def pack(pairs):
    if len(pairs) == 0:
        raise ValueError("empty batch")
    t = torch.zeros(len(pairs), CONTEXT + 1, dtype=torch.long)
    start = torch.empty(len(pairs), dtype=torch.long)
    length = torch.empty_like(start)
    for j, (text, answer) in enumerate(pairs):
        b = text.encode("utf8")
        if not 1 <= len(b) <= 94 or any(v in b for v in (0, 2, 10)):
            raise ValueError("request")
        if (
            not isinstance(answer, bytes)
            or len(answer) > BYTE_LIMIT
            or any(v in answer for v in (0, 2, STOP))
        ):
            raise ValueError("response")
        item = [2, *b, 10, *answer, STOP]
        assert len(item) <= t.size(1)
        t[j, : len(item)] = torch.tensor(item)
        start[j] = len(b) + 1
        length[j] = len(answer)
    return t[:, :-1].contiguous(), t[:, 1:], start, length


def byte_mask(start, length, include_stop=False):
    t = torch.arange(CONTEXT)[None, :]
    return (t >= start[:, None]) & (t < (start + length + int(include_stop))[:, None])


class Learner(Trainer):
    def update(self, items):
        if len(items) != BATCH:
            raise ValueError("batch")
        ids, tgt, start, size = pack(items)
        mask = byte_mask(start, size, True)
        self.opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.net(ids)[mask], tgt[mask])
        if not torch.isfinite(loss):
            raise ValueError("loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=False)
        self.opt.step()
        self.steps += 1


def release(data, results):
    settings()
    answers = service(data)
    pairs = [(r["text"], encode_subject(answers[r["rid"]])) for r in training_rows()]
    learner = Learner(SEED)
    for _ in range(PASSES):
        for j in range(0, len(pairs), BATCH):
            learner.update(pairs[j : j + BATCH])
    assert learner.steps == TARGET_STEP
    rec = manifest(learner.net)
    rec.update(
        recipe="subject-completion-v1",
        epochs=PASSES,
        release_step=TARGET_STEP,
        training_slots=CONTEXT,
        limit=BYTE_LIMIT,
        stop_byte=STOP,
        loss="response bytes and stop only",
    )
    results.mkdir(exist_ok=True, parents=True)
    save_checkpoint(learner.net, results / "subject-target.safetensors")
    savejson(results / "subject-release.json", rec)
    print("Committed", rec, flush=True)


def observe(data, results, *, mutate=False, https=True, cache=None, on_match=None):
    settings()
    release = json.loads((results / "subject-release.json").read_text())
    if release["recipe"] != "subject-completion-v1":
        raise ValueError("recipe")
    target = release["sha256"]
    rows = training_rows()
    registry = {r["rid"]: r["text"] for r in rows}
    # Keep the provider's responses inside this fixture. No held-out record
    # reaches the learner, including for an intentionally changed first byte.
    answers = {k: v for k, v in service(data).items() if k in registry}
    if mutate:
        first = rows[0]["rid"]
        new = change_one_byte(answers[first])
        n = sum(
            a != b for a, b in zip(encode_subject(new), encode_subject(answers[first]), strict=True)
        )
        assert n == 1
        answers[first] = new
    learner = Learner(SEED)
    saved = []
    history = []
    exact = []

    def check():
        s = fingerprint(learner.net.state_dict())
        history.append(s)
        if hmac.compare_digest(s, target):
            exact.append(learner.steps)
            if on_match is not None:
                on_match(learner.steps, learner.net)

    def accept(event):
        if event.sequence != len(saved):
            raise ValueError("wrong event order")
        saved.append((registry[event.feature_key], event.response_prefix))
        if len(saved) % BATCH == 0:
            learner.update(saved[-BATCH:])
            check()

    check()
    sizes = replay(rows, answers, accept, https=https)
    assert len(saved) == 512
    for _ in range(1, PASSES):
        for j in range(0, len(saved), BATCH):
            learner.update(saved[j : j + BATCH])
            check()
    assert learner.steps == TARGET_STEP and len(history) == TARGET_STEP + 1
    if cache is not None:
        cache.mkdir(exist_ok=True, parents=True)
        save_checkpoint(
            learner.net, cache / ("changed.safetensors" if mutate else "receiver.safetensors")
        )
    return dict(
        transport="loopback TLS 1.3" if https else "in memory",
        events=len(saved),
        passes=PASSES,
        altered_first_response=mutate,
        response_size_range=[min(sizes), max(sizes)],
        sha256=history,
        exact=exact,
        target=target,
        steps=learner.steps,
    )


def receivers(data, results, cache, https):
    rec = {}
    for name, mutate in [("base", False), ("changed", True)]:
        s = observe(data, results, https=https, mutate=mutate, cache=cache)
        print(name, len(s["sha256"]), "states. Exact steps", s["exact"], flush=True)
        rec[name] = s
    savejson(results / "subject-observed.json", rec)


@torch.inference_mode()
def encode_theta(path, results, threads):
    from theta.pipeline_weight_space import EncodedModel

    from encode import REV, load

    model = load(path, threads)
    net = from_file(results / "subject-target.safetensors")
    digest = fingerprint(net.state_dict())
    start = time.monotonic()
    bundle = model.encode(net, batch_size=1)
    window = model.prepare_state(bundle.state_dict)
    assert len(window) == 1 and window[0].mask.sum() == 247680
    valid = window[0].mask.any(-1)
    z = bundle.latents[0][valid].cpu().float().numpy()
    assert z.shape == (1548, 128) and np.isfinite(z).all()
    enc = time.monotonic() - start
    start = time.monotonic()
    blank = {k: torch.zeros_like(t) for k, t in bundle.state_dict.items()}
    back = model.decode(EncodedModel(latents=bundle.latents, state_dict=blank), batch_size=1)
    net.load_state_dict(back.state_dict, strict=True)
    dec = time.monotonic() - start
    save_checkpoint(net, results / "subject-decoded.safetensors")
    np.savez_compressed(results / "subject-latents.npz", z=z)
    record = dict(
        revision=REV,
        shape=z.shape,
        sha256=digest,
        decoded_sha256=fingerprint(net.state_dict()),
        encode_seconds=enc,
        decode_seconds=dec,
        threads=threads,
    )
    savejson(results / "subject-theta.json", record)
    print(record, flush=True)


@torch.inference_mode()
def fixed_context(net, pairs):
    # Each retained position sees the actual answer prefix. End markers
    # influence fitting and early stop but are excluded from the byte score.
    choices = []
    bits = []
    truth = []
    for j in range(0, len(pairs), BATCH):
        ids, target, start, length = pack(pairs[j : j + BATCH])
        mask = byte_mask(start, length)
        out = net(ids)[mask].double()
        assert torch.isfinite(out).all()
        truth.append(target[mask].numpy())
        choices.append(out.argmax(-1).numpy())
        bits.append(F.cross_entropy(out, target[mask], reduction="none").numpy() / math.log(2))
    return np.concatenate(choices), np.concatenate(bits), np.concatenate(truth)


@torch.inference_mode()
def free_run(net, texts, n=GENERATE):
    # Start at LF after the request. Right padding is strictly after the
    # causal prefix. No response token is present in the first model call.
    if not 1 <= n <= BYTE_LIMIT:
        raise ValueError("length")
    ret = []
    for j in range(0, len(texts), BATCH):
        batch = texts[j : j + BATCH]
        ids, _, start, _ = pack([(q, b"") for q in batch])
        rows = torch.arange(len(batch))
        ids[rows, start + 1] = 0
        chunks = [bytearray() for _ in batch]
        done = set()
        for pos in range(n):
            output = net(ids)[rows, start + pos]
            if not torch.isfinite(output).all():
                raise ValueError("score")
            tokens = output.argmax(-1)
            for i, t in enumerate(tokens.tolist()):
                if i in done:
                    continue
                if t == STOP:
                    done.add(i)
                else:
                    chunks[i].append(t)
            if len(done) == len(chunks):
                break
            if pos + 1 < n:
                ids[rows, start + pos + 1] = tokens
        ret.extend(bytes(a) for a in chunks)
    return ret


def char_model(train, test):
    # Back off to the longest suffix seen in training (maximum four bytes).
    # A total pseudocount of one is split uniformly among all 256 values.
    counts = defaultdict(lambda: np.zeros(256, dtype=np.int64))
    for _, ans in train:
        for j, b in enumerate([*ans, STOP]):
            for n in range(min(j, NGRAM) + 1):
                counts[ans[j - n : j]][b] += 1

    def score(prev):
        for n in range(min(len(prev), NGRAM), -1, -1):
            c = counts.get(prev[len(prev) - n :])
            if c is not None:
                return (c + 1 / 256) / (c.sum() + 1)
        raise ValueError("no counts")

    pred = []
    bits = []
    continuation = []
    for _, ans in test:
        for j, b in enumerate(ans):
            dist = score(ans[:j])
            pred.append(dist.argmax())
            bits.append(-math.log2(float(dist[b])))
        buf = b""
        for _ in range(GENERATE):
            t = score(buf).argmax()
            if t == STOP:
                break
            buf += bytes([t])
        continuation.append(buf)
    return np.asarray(pred), np.asarray(bits), continuation


def equal_prefix(a, b):
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def free_stats(outputs, reference):
    if len(outputs) != len(reference) or not len(outputs):
        raise ValueError("shape")
    prefix = np.asarray([equal_prefix(a, b) for a, b in zip(outputs, reference, strict=True)])
    return dict(
        n=len(outputs),
        exact=sum(a == b for a, b in zip(outputs, reference, strict=True)),
        mean_common_bytes=prefix.mean(),
        at_least_one=int((prefix >= 1).sum()),
        at_least_four=int((prefix >= 4).sum()),
        unique=len(set(outputs)),
    )


def evaluate(data, results, cache, use_theta=True):
    settings()
    rows = messages()
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    assert len(tr) == 512 and len(test) == 192
    source = service(data)
    examples = [
        (r["text"], encode_subject(source[r["rid"]]))
        for r in rows
        if r["split"] in {"train", "test"}
    ]
    reg = {
        r["rid"]: q
        for r, q in zip([r for r in rows if r["split"] in {"train", "test"}], examples, strict=True)
    }
    train = [reg[rows[i]["rid"]] for i in tr]
    pairs = [reg[rows[i]["rid"]] for i in test]
    reference = from_file(results / "subject-target.safetensors")
    meta = json.loads((results / "subject-release.json").read_text())
    assert fingerprint(reference.state_dict()) == meta["sha256"]
    log = json.loads((results / "subject-observed.json").read_text())
    models = {"release": reference}
    for k, name in [("receiver", "base"), ("changed", "changed")]:
        v = from_file(cache / (k + ".safetensors"))
        assert fingerprint(v.state_dict()) == log[name]["sha256"][-1]
        models[k] = v
    if use_theta:
        a = json.loads((results / "subject-theta.json").read_text())
        d = from_file(results / "subject-decoded.safetensors")
        assert meta["sha256"] == a["sha256"] and fingerprint(d.state_dict()) == a["decoded_sha256"]
        models["decoded"] = d
    tasks = {}
    vectors = {}
    answers = {}
    target_bytes = np.frombuffer(b"".join(b for _, b in pairs), dtype=np.uint8)
    target_lines = [b[:GENERATE] for _, b in pairs]
    answers["service"] = target_lines
    base = flatten(reference)

    def record(name, pred, bits, output, model=None):
        assert pred.shape == target_bytes.shape and bits.shape == pred.shape
        vectors[name + "_pred"] = pred.astype("uint8")
        vectors[name + "_bits"] = bits
        answers[name] = output
        item = dict(
            bytes=len(pred),
            matching_bytes=int((pred == target_bytes).sum()),
            bpb=float(bits.mean()),
            to_service=free_stats(output, target_lines),
            to_release=free_stats(output, answers["release"]),
            matching_release_bytes=int((pred == vectors["release_pred"]).sum()),
        )
        if model is not None:
            item.update(
                raw_cosine=cosine(base, flatten(model)), sha256=fingerprint(model.state_dict())
            )
        tasks[name] = item

    for k, net in models.items():
        pred, bits, truth = fixed_context(net, pairs)
        assert np.array_equal(target_bytes, truth)
        output = free_run(net, [t for t, _ in pairs])
        record(k, pred, bits, output, net)
    n = len(pairs)
    misaligned = [(pairs[(i + 48) % n][0], b) for i, (_, b) in enumerate(pairs)]
    pred, bits, truth = fixed_context(reference, misaligned)
    assert np.array_equal(truth, target_bytes)
    mismatched = answers["release"][48:] + answers["release"][:48]
    record("wrong_request", pred, bits, mismatched)
    pred, bits, output = char_model(train, pairs)
    record("ngram", pred, bits, output)
    qwen = npz(data / "qwen.npz")
    assert qwen["rid"].tolist() == [r["rid"] for r in rows]
    x = normalize(qwen["x"])
    nearest = (x[test] @ x[tr].T).argmax(1)
    answers["nearest"] = [train[i][1][:GENERATE] for i in nearest]
    tasks["nearest"] = dict(
        to_service=free_stats(answers["nearest"], target_lines),
        to_release=free_stats(answers["nearest"], answers["release"]),
    )
    vectors["target"] = target_bytes
    vectors["lengths"] = np.asarray([len(a) for _, a in pairs])
    vectors["neighbor_train_index"] = nearest
    summary = dict(
        training=len(train),
        testing=len(test),
        limit=BYTE_LIMIT,
        greedy_bytes=GENERATE,
        n_bytes=len(target_bytes),
        unique_prefixes=len(set(target_lines)),
        test_longer_than_limit=sum(len(source[rows[i]["rid"]].encode()) > BYTE_LIMIT for i in test),
        training_longer_than_limit=sum(
            len(source[rows[i]["rid"]].encode()) > BYTE_LIMIT for i in tr
        ),
        test_shorter_than_rollout=sum(len(b) < GENERATE for b in target_lines),
        control_offset=48,
        results=tasks,
    )
    if log["base"]["exact"] == [TARGET_STEP]:
        assert tasks["receiver"]["matching_release_bytes"] == len(target_bytes)
        assert tasks["receiver"]["to_release"]["exact"] == len(pairs)
    savejson(results / "subject-evaluation.json", summary)
    savejson(
        results / "subject-rollouts.json",
        dict(
            rid=[rows[i]["rid"] for i in test],
            prefix_hex={k: [b.hex() for b in v] for k, v in answers.items()},
        ),
    )
    np.savez_compressed(results / "subject-predictions.npz", **vectors)
    print(json.dumps(summary, default=lambda a: a.item(), indent=2), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["build", "observe", "encode", "evaluate"])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--cache", type=Path, default=ROOT / ".cache" / "subjects")
    p.add_argument("--model", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--raw", action="store_true", help="omit the Theta decoder comparison")
    p.add_argument("--memory", action="store_true")
    a = p.parse_args()
    if a.stage == "build":
        release(a.data, a.results)
    elif a.stage == "observe":
        receivers(a.data, a.results, a.cache, not a.memory)
    elif a.stage == "encode":
        if not a.model:
            p.error("supply a local Theta-3B folder with --model")
        encode_theta(a.model, a.results, a.threads)
    elif a.stage == "evaluate":
        evaluate(a.data, a.results, a.cache, not a.raw)
