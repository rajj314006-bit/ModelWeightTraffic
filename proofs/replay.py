"""Compare the scientific records in a new reproduce.py run to the release.

The only dependency is NumPy. Use the same scope flags as the experiment.
This is a strict, same-environment comparison. It cannot show how a file
was created, authenticate a report or detect fabricated matching files.
Only process trusted, local experiment directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIMING = frozenset(
    """
    seconds wall_seconds batch_seconds times new_batches build_warmup_seconds
    stream_seconds encode_seconds decode_seconds export_seconds compiled_seconds
    eager_seconds compile_seconds replay_seconds update_p50_ms update_p95_ms
    """.split()
)
DATA = """
messages.jsonl base.jsonl rotate.jsonl transport.json features.npz teacher.npz
independent.npz qwen.npz subjects.jsonl alternate/features.npz alternate/teacher.npz
"""
MAIN = """
digests.json heads.npz independent_heads.npz independent-qwen.npz transfer.json
behavior.json decisions.npz sensitivity.json shuffle.json forecast.json forecast_runs.json
prompt.json alternate_heads.npz alternate_decisions.npz alarm.json stratified.json
paired-catalog.json shift.json theta.json latents.npz decoded.npz space.json
text-theta.npz text-theta.json text-space.json sets.npz uncertainty.json
"""
WHOLE = """
byte-target.safetensors byte-release.json byte-observed.json byte-latents.npz
byte-theta.json byte-decoded.safetensors byte-decisions.npz byte-space.json
byte-refined.safetensors byte-refined-code.npz refine-trace.json refine-decisions.npz
refine.json subject-target.safetensors subject-release.json subject-observed.json
subject-latents.npz subject-theta.json subject-decoded.safetensors subject-evaluation.json
subject-predictions.npz subject-rollouts.json subject-audit.json
"""
PUBLIC = """
receipts.json fullgraph.json binding-SmolLM3-3B.json binding-theta-3B.json
"""
MODEL_METADATA = "model.json alternate/model.json subject-model.json independent.json qwen.json"


def selection(*, whole=False, compiled=False, full=False, bitext=False):
    """Planned comparisons. Extra files never compensate for a missing observation."""
    if bitext and not full:
        raise ValueError("The external comparison requires --full")
    inputs = DATA.split()
    results = MAIN.split()
    if compiled or full:
        results.append("compiled.json")
    if whole or full:
        results.extend(WHOLE.split())
    if full:
        inputs.extend(MODEL_METADATA.split())
        results.extend(PUBLIC.split())
    if bitext:
        results.extend(["external.json", "extra-holdout.json"])
    return sorted(["data/" + k for k in inputs] + ["results/" + k for k in results])


def scientific_fields(obj, ignore):
    if type(obj) is dict:
        return {k: scientific_fields(v, ignore) for k, v in obj.items() if k not in ignore}
    if type(obj) is list:
        return [scientific_fields(v, ignore) for v in obj]
    return obj


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def canonical(value):
    return json.dumps(
        value, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def digest(path, memory=False):
    """Hash JSON by content, NumPy containers by named tensors, other files by bytes."""
    if path.suffix == ".npz":
        entries = {}
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                a = archive[name]
                if name in entries or a.dtype.fields or a.dtype.hasobject:
                    raise ValueError("Unsupported or repeated array")
                entries[name] = [
                    a.dtype.str,
                    a.shape,
                    hashlib.sha256(a.tobytes(order="C")).hexdigest(),
                ]
        return hashlib.sha256(canonical(entries)).hexdigest()
    if path.suffix == ".json":
        ignore = TIMING | {"transport", "stream"} if memory else TIMING
        raw = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
        return hashlib.sha256(canonical(scientific_fields(raw, ignore))).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(reference, fresh, *, whole=False, compiled=False, full=False, bitext=False, memory=False):
    reference = reference.resolve()
    fresh = fresh.resolve()
    if fresh == reference or not (fresh / ".experiment").is_file():
        raise ValueError("Supply a separate reproduce.py output directory")
    if memory and full:
        raise ValueError("Full measurements require local HTTPS")
    mode = dict(whole=whole or full, compiled=compiled or full, full=full, bitext=bitext)
    selected = selection(**mode)
    expected = {}
    observed = {}
    differences = []
    for relative in selected:
        expected[relative] = digest(reference / relative, memory)
        try:
            observed[relative] = digest(fresh / relative, memory)
        except FileNotFoundError:
            observed[relative] = None
        if observed[relative] != expected[relative]:
            differences.append(relative)
    return dict(
        format="traffic-weight-lab/replay-comparison/v1",
        scope={**mode, "ignore_transport": memory},
        checked=len(selected),
        matched=len(selected) - len(differences),
        missing=[k for k, v in observed.items() if v is None],
        differences=differences,
        reference_sha256=hashlib.sha256(canonical(expected)).hexdigest(),
        observed_sha256=hashlib.sha256(canonical(observed)).hexdigest(),
        records=observed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--whole", action="store_true", help="Also check both complete model runs")
    p.add_argument("--compile", action="store_true", help="Also check the compiler output")
    p.add_argument("--full", action="store_true", help="All local models, compiler and bindings")
    p.add_argument("--bitext", action="store_true", help="Also check the two optional holdouts")
    p.add_argument("--memory", action="store_true", help="Allow in-memory transport fields")
    p.add_argument("--json", action="store_true", help="Print all observed record hashes")
    args = p.parse_args()
    try:
        result = audit(
            ROOT,
            args.run,
            whole=args.whole,
            compiled=args.compile,
            full=args.full,
            bitext=args.bitext,
            memory=args.memory,
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        verdict = "DIFFERENT" if result["differences"] else "PASS"
        print(verdict, result["matched"], "of", result["checked"], "selected records match")
        print("Reference SHA-256", result["reference_sha256"])
        print("Observed  SHA-256", result["observed_sha256"])
        for item in result["differences"]:
            print("Missing" if item in result["missing"] else "Changed", item)
    return int(bool(result["differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
