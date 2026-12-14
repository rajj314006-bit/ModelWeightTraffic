"""Portable entry points for local compilation, prediction and Theta snapshots."""

from __future__ import annotations

import argparse
import hmac
import json
import sys
import tempfile
from pathlib import Path

from .compare import compare
from .core import (
    Receiver,
    Schema,
    check_digest,
    identifier,
    load_model,
    one_json,
    read_stream,
    records,
    require,
)
from .text import TEXT_SPACE, text_record


def probes(path, schema):
    if path is None:
        return []
    rows = []
    seen = set()
    for row in records(path):
        if schema.feature_space == TEXT_SPACE:
            row = text_record(schema, row, probe=True)
        require(row, ["id", "features"])
        rid = identifier(row["id"])
        if rid in seen:
            raise ValueError("Duplicate probe ID")
        seen.add(rid)
        rows.append(row)
    return rows


def predict(model, cases):
    return [dict(id=r["id"], **model.predict(r["features"])) for r in cases]


def compile_stream(args):
    schema = Schema.from_dict(one_json(args.schema))
    target = None
    if args.target is not None:
        target = check_digest(args.target)
    if args.target_file:
        target = check_digest(one_json(args.target_file)["sha256"])
    cases = probes(args.probes, schema)
    if args.emit_hits and target is None:
        raise ValueError("--emit-hits requires a target")
    for case in cases:
        schema.vector(case["features"])
    reserved = {v["id"] for v in cases}
    if args.out.exists():
        raise ValueError("Choose a new output directory")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "run"
        work.mkdir()
        engine = Receiver(schema, args.backend, work / "update.aten.txt")
        hits = []
        with (work / "trajectory.jsonl").open("x", encoding="utf8") as log:

            def inspect(state):
                step = engine.count
                code = state.sha256
                hit = target is not None and hmac.compare_digest(code, target)
                row = dict(
                    update=step, sha256=code, target_match=hit if target is not None else None
                )
                if hit:
                    row["predictions"] = predict(state, cases)
                    hits.append(step)
                    if args.emit_hits:
                        print(
                            json.dumps(dict(row, kind="prefix_hit"), allow_nan=False),
                            file=sys.stderr,
                            flush=True,
                        )
                    # Repeated hits have identical bytes under the digest convention.
                    if len(hits) == 1:
                        (work / "matched.twhead").write_bytes(state.encode())
                log.write(json.dumps(row, allow_nan=False) + "\n")

            inspect(engine.state)
            source = (
                read_stream(sys.stdin.buffer) if str(args.events) == "-" else records(args.events)
            )
            for record in source:
                if schema.feature_space == TEXT_SPACE:
                    record = text_record(schema, record)
                if "id" in record and identifier(record["id"]) in reserved:
                    raise ValueError("Probe and training IDs overlap")
                inspect(engine.admit(record))
        if engine.count < 1:
            raise ValueError("Empty stream")
        current = engine.state
        (work / "final.twhead").write_bytes(current.encode())
        summary = dict(
            backend=args.backend,
            observations=engine.count,
            states_checked=engine.count + 1,
            target=target,
            exact_updates=hits,
            final_sha256=current.sha256,
            final_predictions=predict(current, cases),
        )
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        if args.out.exists():
            raise ValueError("Output appeared while running")
        work.rename(args.out)
    return summary


def main(argv=None):
    tokens = sys.argv[1:] if argv is None else argv
    if tokens and tokens[0] == "guard":
        from .guard import main as guard_main

        return guard_main(tokens[1:])
    p = argparse.ArgumentParser(prog="traffic-weights", description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("guard", help="Inspect a local model file, stream or download folder")
    c = sub.add_parser("compile", help="Lower paired JSON lines into a local model")
    c.add_argument("--schema", type=Path, required=True)
    c.add_argument("--events", type=Path, required=True, help="JSONL file or - for standard input")
    c.add_argument(
        "--emit-hits",
        action="store_true",
        help="Write immediate valid-prefix hit records to stderr before end of input",
    )
    c.add_argument("--probes", type=Path)
    c.add_argument("--backend", choices=["numpy", "inductor"], default="numpy")
    group = c.add_mutually_exclusive_group()
    group.add_argument("--target", help="Full SHA-256 of the desired inference record")
    group.add_argument("--target-file", type=Path, help="JSON object containing sha256")
    c.add_argument("--out", type=Path, required=True, help="New directory")
    q = sub.add_parser("predict", help="Run a saved state on independent probes")
    q.add_argument("--probes", type=Path, required=True)
    d = sub.add_parser(
        "compare", help="Compare exact bytes, behavior and optional Theta descriptors"
    )
    d.add_argument("--left", type=Path, required=True)
    d.add_argument("--right", type=Path, required=True)
    d.add_argument("--left-theta", type=Path)
    d.add_argument("--right-theta", type=Path)
    d.add_argument("--probes", type=Path, required=True)
    lape = sub.add_parser(
        "shapes", help="List pinned Theta output layer shapes without a model download"
    )
    lape.add_argument("--classes", type=int, help="Filter by number of labels")
    t = sub.add_parser("embed", help="Encode local weights with a preverified Theta-3B snapshot")
    t.add_argument("--theta", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--threads", type=int, default=4)
    for cmd in (q, t):
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--expected", help="Reject unless the model file has this full SHA-256")
    args = p.parse_args(argv)
    try:
        if args.action == "compile":
            result = compile_stream(args)
        elif args.action == "shapes":
            from .theta import REVISION, supported

            if args.classes is not None and not 2 <= args.classes <= 256:
                raise ValueError("Classes must be in the range 2 to 256")
            result = dict(
                revision=REVISION,
                shape_order=["classes", "features"],
                layers=supported(args.classes),
            )
        elif args.action == "compare":
            left = load_model(args.left)
            result = compare(
                left,
                load_model(args.right),
                probes(args.probes, left.schema),
                args.left_theta,
                args.right_theta,
            )
        else:
            state = load_model(args.model, args.expected)
            if args.action == "predict":
                result = dict(
                    sha256=state.sha256,
                    labels=list(state.schema.labels),
                    predictions=predict(state, probes(args.probes, state.schema)),
                )
            else:
                from .theta import embed

                result = embed(state, args.theta, args.out, args.threads)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError, ArithmeticError, RuntimeError) as exc:
        print("traffic-weights error —", exc, file=sys.stderr)
        return 2
    return 0
