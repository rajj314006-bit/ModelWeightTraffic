"""Offline byte accounting and behavioral comparisons of saved model previews."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import wire
from .analysis import DATA
from .assets import PINS
from .estimate import EVIDENCE, measure
from .prefix import sha

PRIMARY = "SmolLM3-3B"
SMALL = ("SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B")
VARIANTS = (
    "progressive-16",
    "progressive-8",
    "progressive-4",
    "progressive-6",
    "uniform-8",
    "uniform-4",
    "uniform-6",
    "high-8",
)


def file(path):
    return json.loads(Path(path).read_text())


def original_files(name):
    if name == PRIMARY:
        return [
            dict(name=x["path"], bytes=x["bytes"], sha256=x["sha256"])
            for x in file(DATA / "releases.json")[PRIMARY]["files"]
            if x["path"].endswith(".safetensors")
        ]
    p = PINS[name]
    return [dict(name="model.safetensors", bytes=p["bytes"], sha256=p["sha256"])]


def budget(manifest, variant):
    kind, level = variant.split("-")
    bits = int(level)
    table = manifest["original"]
    other = table["vectors"] + table["headers"]
    n = table["matrices"] // 2
    blocks = n // 64
    if n % 64 or n <= 0 or 2 * n != table["matrices"]:
        raise ValueError("Alignment error")
    if variant == "progressive-16":
        total = wire.costs(manifest)[16]
        escapes = total - (other + 90 * blocks)
        if not 0 <= escapes <= 2 * n or escapes % 2:
            raise ValueError("Inconsistent escape count")
        return total
    return other + n * bits // 8 + (0 if kind == "high" else 2 * blocks)


def routing(row, full):
    probes = [
        r
        for line in (DATA / "messages.jsonl").read_text().splitlines()
        if (r := json.loads(line))["split"] == "test"
    ]
    audit = np.array(["ABCD".index(r["audit"]) for r in probes])
    if (
        row["route_inputs"] != full["route_inputs"]
        or row["generation_inputs"] != full["generation_inputs"]
    ):
        raise ValueError("Different prompts")
    logits, reference = [np.asarray(x["logits"]) for x in (row, full)]
    if logits.shape != (192, 4) or not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    guess = logits.argmax(1)
    hit = guess == reference.argmax(1)
    sorted_values = np.sort(logits, axis=1)
    gap = sorted_values[:, -1] - sorted_values[:, -2]
    strata = {}
    for threshold in (0, 1, 2, 4, 8):
        mask = gap >= threshold
        strata[str(threshold)] = dict(n=int(mask.sum()), matching=int(hit[mask].sum()))
    pairs = list(zip(row["generated"], full["generated"], strict=True))
    if len(pairs) != 192 or not all(1 <= len(a) <= 12 for a, _ in pairs):
        raise ValueError("Invalid generations")
    result = dict(
        routes=int(hit.sum()),
        gold=int((guess == audit).sum()),
        first_generated=sum(a[0] == b[0] for a, b in pairs),
        whole_generated=sum(a == b for a, b in pairs),
        gap=strata,
    )
    if row is full:
        with np.load(DATA / "teacher.npz", allow_pickle=False) as labels:
            lookup = dict(zip(labels["rid"], labels["logits"].argmax(1), strict=True))
            result["prior_routes"] = sum(
                int(lookup[r["rid"]] == g) for r, g in zip(probes, guess, strict=True)
            )
        old = {
            r["rid"]: r
            for line in (DATA / "subjects.jsonl").read_text().splitlines()
            if (r := json.loads(line))
        }
        eos = file(DATA / "subject-model.json")["eos"]
        result["prior_generated"] = sum(
            old[r["rid"]]["token_ids"] + ([eos] if old[r["rid"]]["stopped"] else []) == a
            for r, a in zip(probes, row["generated"], strict=True)
        )
    return result


def summarize(folder):
    name = folder.name
    package = file(folder / "transfer.json")
    table = package["manifest"]
    if (
        table["files"] != original_files(name)
        or table["format"] != wire.FORMAT
        or package["manifest_sha256"] != sha(wire.canonical(table))
    ):
        raise ValueError("Manifest mismatch")
    raw = sum(p["bytes"] for p in table["files"])
    if raw != sum(table["original"].values()) or [s["bits"] for s in table["stages"]] != [
        4,
        6,
        8,
        16,
    ]:
        raise ValueError("Invalid original size or stages")
    stream = budget(table, "progressive-16")
    full = file(folder / "progressive-16.json")
    if full["reconstructed"] != [p["sha256"] for p in table["files"]]:
        raise ValueError("Incomplete exact restoration")
    reference = np.array(full["top"])
    variants = {}
    for tag in VARIANTS:
        row = full if tag == "progressive-16" else file(folder / (tag + ".json"))
        if (
            row["model"] != name
            or tag != f"{row['kind']}-{row['bits']}"
            or row["bytes"] != budget(table, tag)
        ):
            raise ValueError("Byte or variant mismatch")
        if row["kind"] == "progressive" and row["bytes"] != wire.costs(table)[row["bits"]]:
            raise ValueError("Stage byte count mismatch")
        if any(
            row[k] != full[k]
            for k in ("start", "token_sha256", "probe_sha256", "tokens", "text_bytes")
        ):
            raise ValueError("Probe or tokenizer mismatch")
        if len(row["top"]) != sum(row["tokens"]):
            raise ValueError("Wrong number of decisions")
        bpb, top = measure(row)
        count = int((np.asarray(row["top"]) == reference).sum())
        stats = dict(
            bytes=row["bytes"],
            pct_source=100 * row["bytes"] / raw,
            pct_stream=100 * row["bytes"] / stream if row["kind"] == "progressive" else None,
            matches=count,
            total=len(reference),
            agreement=100 * count / len(reference),
            bits_per_byte=bpb,
            true_next_pct=top,
        )
        if name == PRIMARY:
            stats.update(routing(row, full))
        variants[tag] = stats
    return dict(
        original_bytes=raw,
        stream_bytes=stream,
        table_bytes=len(wire.canonical(table)),
        variants=variants,
    )


def timings(record, stages):
    folder = stages / record["model"]
    package = file(folder / "transfer.json")
    if package["manifest_sha256"] != record["manifest_sha256"]:
        raise ValueError("Different transfer")
    table = package["manifest"]
    sizes = wire.costs(table)
    if set(record["controls"]) != {"flipped_prefix", "truncated_middle", "flipped_suffix"}:
        raise ValueError("Missing controls")
    for t in record["trials"]:
        p = file(folder / f"progressive-{t['bits']}.json")
        if (
            t["verified"] != [x["sha256"] for x in table["files"]]
            or t["reconstructed"] != p["reconstructed"]
            or t["top"] != p["top"][: sum(p["tokens"][:8])]
            or t["prefix_bytes"] != sizes[t["bits"]]
            or t["total_bytes"] != sizes[16]
            or t["tls"] != "TLSv1.3"
            or not t["prefix_bytes"] <= t["client_bytes_at_result"] <= t["total_bytes"]
        ):
            raise ValueError("Timing trial did not run the expected partial model")
        stamp = t["moments"]
        paused = t["mode"] == "paused"
        last = stamp["server_finished/rest" if paused else "server_finished/all"]
        ready = stamp["preview_returned"]
        elapsed = ready - stamp[f"client_stage_{wire.codec.BUDGETS.index(t['bits']) + 1}"]
        margin = min(stamp["client_stage_4"], last) - ready
        if (
            elapsed <= 0
            or not np.isclose(t["processing_seconds"], elapsed)
            or not np.isclose(t["lead_seconds"], margin)
            or not np.isclose(
                t["break_even_mbps"], 8 * (sizes[16] - t["prefix_bytes"]) / elapsed / 1e6
            )
            or (paused and (stamp["server_started/rest"] <= ready or t["early"] is not None))
            or (not paused and (margin > 0) != t["early"])
        ):
            raise ValueError("Incorrect timing claim")


def all_stages(root=EVIDENCE / "stages"):
    return {name: summarize(root / name) for name in (*SMALL, PRIMARY) if (root / name).is_dir()}


if __name__ == "__main__":
    for model, record in all_stages().items():
        print(model, "source", record["original_bytes"], "stream", record["stream_bytes"])
        for variant, stats in record["variants"].items():
            print(
                variant,
                stats["matches"],
                "/",
                stats["total"],
                round(stats["agreement"], 2),
                "%",
                round(stats["bits_per_byte"], 5),
                "bpb",
                stats.get("routes", ""),
                stats.get("whole_generated", ""),
            )
    timings(file(EVIDENCE / "initial-timing.json"), EVIDENCE / "stages")
