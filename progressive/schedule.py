"""Prepare a public, byte-disjoint HTTP range schedule for final Pythia files.

Preparation uses one verified full stream. Publish only the offsets and
digests. No full file is saved or passed to the stage receiver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .assets import CHUNK, PINS, WEIGHTS, get_range, metadata
from .estimate import SIZES, read_records
from .prefix import sha, unique
from .ranges import get_prefix
from .wire import canonical

STEP = 143000
DATA = Path(__file__).resolve().parents[1] / "data"
FIRST = "embed_out.weight"
SECOND = "gpt_neox.embed_in.weight"
VOCAB = 50304
SECTIONS = ("restricted", "vocabulary", "complete")


def probes(root):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    start = json.loads((root / "config.json").read_text())["bos_token_id"]
    prompt = json.loads((DATA / "model.json").read_text())["prompt"]
    texts = [
        r["text"]
        for line in (DATA / "messages.jsonl").read_text().splitlines()
        if (r := json.loads(line))["split"] == "test"
    ]

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    natural = [encode(x) for x in texts]
    routing = [[start] + encode(prompt + "\nTicket: " + s + "\nAnswer:") for s in texts]
    choices = [encode(" " + s) for s in "ABCD"]
    if len(texts) != 192 or any(len(c) != 1 for c in choices):
        raise ValueError("Unexpected public probes")
    return dict(natural=natural, routing=routing, start=start, choices=[v[0] for v in choices])


def rows(probe):
    used = {probe["start"]}
    for line in probe["routing"]:
        used.update(line)
    for line in probe["natural"]:
        used.update(line[:-1])
    return sorted(used)


def group(indices, limit=32, *, vocab=VOCAB):
    """Minimize covered rows given at most limit intervals on a linear axis."""
    x = sorted(set(indices))
    if (
        not x
        or not all(type(i) is int for i in x)
        or type(vocab) is not int
        or not 0 <= x[0] <= x[-1] < vocab
        or type(limit) is not int
        or not 1 <= limit <= vocab
    ):
        raise ValueError("Invalid vocabulary rows")
    costs = sorted((x[i - 1] - x[i] + 1, i) for i in range(1, len(x)) if x[i] > x[i - 1] + 1)
    ends = sorted(i for _, i in costs[: limit - 1]) + [len(x)]
    return [(x[i], x[j - 1] + 1) for i, j in zip([0] + ends[:-1], ends, strict=True)]


def complement(intervals, n):
    result = []
    i = 0
    for a, b in intervals:
        if not i <= a < b <= n:
            raise ValueError("Invalid intervals")
        if i < a:
            result.append((i, a))
        i = b
    if i < n:
        result.append((i, n))
    return result


def head(raw):
    n = 8 + int.from_bytes(raw[:8], "little")
    if not 10 <= n <= 1024**2 + 8 or n > len(raw):
        raise ValueError("Bad layout")
    table = json.loads(raw[8:n].decode("utf-8"), object_pairs_hook=unique)
    table.pop("__metadata__", None)
    return table, n


def layout(raw, size):
    table, offset = head(raw)
    first, second = table[FIRST], table[SECOND]
    dtype = first["dtype"]
    height, width = first["shape"]
    stride = {"F16": 2, "F32": 4}[dtype] * width
    n = stride * height
    if (
        height != VOCAB
        or dtype != second["dtype"]
        or first["shape"] != second["shape"]
        or first["data_offsets"] != [0, n]
        or second["data_offsets"] != [n, 2 * n]
        or offset + 2 * n >= size
    ):
        raise ValueError("Wrong storage layout")
    return offset, stride


def plan(name, raw, probe):
    base, stride = layout(raw, PINS[name]["checkpoints"][str(STEP)]["bytes"])
    return partition(name, base, stride, sha(raw[:base]), probe)


def partition(name, base, stride, header_digest, probe):
    pin = PINS[name]["checkpoints"][str(STEP)]
    size = pin["bytes"]
    middle = base + VOCAB * stride
    tail = middle + VOCAB * stride
    fields = rows(probe)
    lookup = group(fields)
    readout = group(probe["choices"], 1)
    parts = []

    def add(stage, start, stop):
        while start < stop:
            end = min(start + CHUNK, stop)
            parts.append(dict(stage=stage, start=start, end=end))
            start = end

    add(1, 0, base)
    add(1, tail, size)
    for kind, intervals, initial, later in ((1, readout, base, 2), (1, lookup, middle, 3)):
        for a, b in intervals:
            add(kind, initial + a * stride, initial + b * stride)
        for a, b in complement(intervals, VOCAB):
            add(later, initial + a * stride, initial + b * stride)
    parts.sort(key=lambda x: x["start"])
    cursor = 0
    for p in parts:
        if p["start"] != cursor or not cursor < p["end"] <= size:
            raise ValueError("Nonpartitioning schedule")
        cursor = p["end"]
    if cursor != size:
        raise ValueError("Incomplete schedule")
    return dict(
        model=name,
        step=STEP,
        bytes=size,
        sha256=pin["sha256"],
        header_bytes=base,
        header_sha256=header_digest,
        stride=stride,
        input_rows=len(fields),
        input_loaded=sum(b - a for a, b in lookup),
        output_rows=len(probe["choices"]),
        output_loaded=sum(b - a for a, b in readout),
        probe_sha256=sha(canonical(probe)),
        ranges=parts,
    )


def validate(spec, probe):
    """Rebuild offsets from study A's layout and the fixed public probes.

    A structural check cannot authenticate a schedule. Distribute its digest
    through an independently trusted channel before the first range request.
    """
    name = spec["model"]
    case = next(r for r in read_records() if r["model"] == name and r["step"] == STEP)
    point = case["prefixes"]["128"]
    stride = {"F16": 2, "F32": 4}[point["dtype"]] * point["width"]
    base = point["bytes"] - 128 * stride
    if case["sha256"] != spec["sha256"] or not 10 <= base <= 1024**2 + 8:
        raise ValueError("Incorrect file or header")
    expected = partition(name, base, stride, spec["header_sha256"], probe)
    spans = spec["ranges"]
    if len(spans) != len(expected["ranges"]) or spans[0]["sha256"] != spec["header_sha256"]:
        raise ValueError("Incorrect number of ranges or header digest")
    for span, original in zip(spans, expected["ranges"], strict=True):
        digest = span["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or bytes.fromhex(digest).hex() != digest
        ):
            raise ValueError("Invalid range digest")
        original["sha256"] = digest
    if canonical(expected) != canonical(spec):
        raise ValueError("Incorrect range specification")


def location(name):
    pin = PINS[name]
    rev = pin["checkpoints"][str(STEP)]["revision"]
    return f"https://huggingface.co/{pin['repo']}/resolve/{rev}/{WEIGHTS}"


def prepare(plan, read):
    """Verify the complete file across sequential reads before releasing span digests."""
    whole = hashlib.sha256()
    spans = plan["ranges"]
    i = 0
    inner = hashlib.sha256()
    marks = []
    for start in range(0, plan["bytes"], CHUNK):
        stop = min(start + CHUNK, plan["bytes"])
        data = memoryview(read(start, stop))
        if len(data) != stop - start:
            raise ValueError("Wrong byte count")
        whole.update(data)
        cursor = start
        while cursor < stop:
            limit = min(stop, spans[i]["end"])
            inner.update(data[cursor - start : limit - start])
            if limit == spans[i]["end"]:
                marks.append(inner.hexdigest())
                inner = hashlib.sha256()
                i += 1
            cursor = limit
    if whole.hexdigest() != plan["sha256"] or i != len(spans) or plan["header_sha256"] != marks[0]:
        raise ValueError("Source failed verification")
    return dict(plan, ranges=[dict(p, sha256=h) for p, h in zip(spans, marks, strict=True)])


def receive(spec, stage, read, storage):
    """Only dispatch requests for the current stage. Check each response."""
    items = [p for p in spec["ranges"] if p["stage"] == stage]

    def fetch_one(p):
        a, b = p["start"], p["end"]
        data = read(a, b)
        if len(data) != b - a or sha(data) != p["sha256"]:
            raise ValueError("Unauthorized range contents")
        storage[a:b] = data
        return len(data)

    with ThreadPoolExecutor(3) as pool:
        sizes = list(pool.map(fetch_one, items))
    return len(sizes), sum(sizes)


def source(name, root, download):
    pin = PINS[name]["checkpoints"][str(STEP)]
    if download:
        return lambda a, b: get_range(location(name), a, b, pin["bytes"])
    local = root / f"step{STEP}" / WEIGHTS

    def read(a, b):
        with local.open("rb") as f:
            f.seek(a)
            return f.read(b - a)

    return read


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    panel = read_records()
    for name in args.names:
        dest = args.out / (name + ".json")
        if dest.exists():
            raise FileExistsError(dest)
        r = next(r for r in panel if r["model"] == name and r["step"] == STEP)
        root = args.models / name
        metadata(name, root, args.download)
        header = get_prefix(r, args.cache, args.download)
        spec = plan(name, header, probes(root))
        start = time.perf_counter()
        result = prepare(spec, source(name, root, args.download))
        print(
            name,
            len(result["ranges"]),
            "spans verified",
            round(time.perf_counter() - start, 2),
            "s",
            flush=True,
        )
        with dest.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--names", nargs="+", choices=SIZES, default=list(SIZES))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--download", action="store_true", help="Read another 1.02 GB from public releases"
    )
    run(cli.parse_args())
