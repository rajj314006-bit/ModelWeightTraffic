"""Rebuild metrics in an isolated folder. No external connections.

By default use cached local feature vectors, hard-label sources, and pinned
Theta tensors. --full with --models reruns the published checkpoints and the
live solver on a CPU. The official Theta stage is the most expensive part.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIN_FILES = ("releases.json", "layouts.json", "qwen-release.json")
FIXTURES = (
    "features.npz",
    "teacher.npz",
    "model.json",
    "subject-model.json",
    "subjects.jsonl",
    "independent.npz",
    "independent.json",
    "qwen.npz",
    "qwen.json",
    "alternate/features.npz",
    "alternate/teacher.npz",
    "alternate/model.json",
)


def build(
    dest,
    model_root=None,
    compile_graphs=False,
    memory=False,
    resume=False,
    whole=False,
    bitext=None,
):
    dest = dest.resolve()
    if (
        dest == ROOT
        or dest in ROOT.parents
        or any(dest.is_relative_to(ROOT / a) for a in ("data", "results", "src", "tests", ".cache"))
    ):
        raise ValueError("Choose a separate results directory, for example ./rerun")
    if dest.exists() and any(dest.iterdir()) and not (resume and (dest / ".experiment").is_file()):
        raise ValueError("Choose a new directory or resume an existing experiment with --resume")
    if model_root and memory:
        raise ValueError("The full measurement includes local HTTPS inference. Omit --memory.")
    if bitext is not None:
        if not model_root or not bitext.is_file():
            raise ValueError("--bitext needs a local CSV and --full --models")
        bitext = bitext.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    (dest / ".experiment").write_text("Local weight/behavior experiment v1\n")
    (dest / "data").mkdir(exist_ok=True)
    (dest / "results").mkdir(exist_ok=True)
    shutil.copytree(
        ROOT / "src", dest / "src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(ROOT / "demo.py", dest / "demo.py")
    shutil.copy2(ROOT / "watch.py", dest / "watch.py")
    shutil.copy2(ROOT / "monitor.py", dest / "monitor.py")
    shutil.copy2(ROOT / "recognize.py", dest / "recognize.py")
    for name in PIN_FILES + (() if model_root else FIXTURES):
        p = dest / "data" / name
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / "data" / name, p)
    environment = os.environ.copy()
    environment.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        TORCHINDUCTOR_CACHE_DIR=str(dest / ".cache" / "inductor"),
        HF_HOME=str(dest / ".cache" / "hf"),
    )

    def run(name, *args):
        print("Running", name, *args, flush=True)
        subprocess.run(
            [sys.executable, "-u", str(dest / "src" / (name + ".py")), *map(str, args)],
            cwd=dest,
            env=(
                {**environment, "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "16", "MALLOC_ARENA_MAX": "2"}
                if name == "generate_subjects"
                else environment
            ),
            check=True,
        )

    flags = ["--memory"] if memory else []
    run("messages")
    if model_root:
        model_root = model_root.resolve()
        from models import check

        check(model_root)
        run("release", model_root)
        run("backbone", model_root / "SmolLM3-3B")
        run("backbone", model_root / "SmolLM3-3B", "--alternate", "--threads", "2")
        run("independent", model_root / "all-MiniLM-L6-v2")
        run("qwen", model_root / "Qwen3-Embedding-0.6B")
        run("generate_subjects", model_root / "SmolLM3-3B", "--threads", "2")
    run("traffic", *flags)
    run("fit")
    run("transfer", *flags)
    if compile_graphs or model_root:
        run("compiled", *flags)
    run("evaluate")
    run("forecast")
    run("prompt_test", *flags)
    run("alarm")
    run("stratified")
    run("catalog")
    if bitext:
        run("external", bitext, model_root)
        run("shift", "--csv", bitext, "--models", model_root)
    else:
        run("shift")
    if whole or model_root:
        run("build_byte")
        run("observe", *flags)
        if model_root:
            run("byte_space", "--model", model_root / "theta-3B")
            run("refine", "--model", model_root / "theta-3B", "--threads", "2")
        else:
            a = json.loads((dest / "results/byte-observed.json").read_text())
            b = json.loads((ROOT / "results/byte-observed.json").read_text())
            if all(a[k]["sha256"] == b[k]["sha256"] for k in ("base", "alternate")):
                for name in ("byte-latents.npz", "byte-theta.json", "byte-decoded.safetensors"):
                    shutil.copy2(ROOT / "results" / name, dest / "results" / name)
                run("byte_space")
                for name in (
                    "refine-trace.json",
                    "byte-refined.safetensors",
                    "byte-refined-code.npz",
                ):
                    shutil.copy2(ROOT / "results" / name, dest / "results" / name)
                run("refine")
            else:
                print("Byte model hashes differ on this computer. Reporting raw behavior only.")
                run("byte_space", "--raw")
        run("subjects", "build")
        run("subjects", "observe", *flags)
        if model_root:
            run("subjects", "encode", "--model", model_root / "theta-3B", "--threads", "2")
            run("subjects", "evaluate")
        else:
            live_subject = json.loads((dest / "results/subject-release.json").read_text())
            stored_subject = json.loads((ROOT / "results/subject-release.json").read_text())
            if live_subject["sha256"] == stored_subject["sha256"]:
                for name in (
                    "subject-latents.npz",
                    "subject-theta.json",
                    "subject-decoded.safetensors",
                ):
                    shutil.copy2(ROOT / "results" / name, dest / "results" / name)
                run("subjects", "evaluate")
            else:
                print("Subject release hash differs. Omitting the decoded comparison.")
                run("subjects", "evaluate", "--raw")
        run("writing_audit")
    if model_root:
        run("fullgraph", model_root / "SmolLM3-3B")
        run("binding", model_root, "SmolLM3-3B")
        run("text_space", "--model", model_root / "theta-3B")
        run("encode", model_root / "theta-3B")
        run("binding", model_root, "theta-3B", "--threads", "4")
    else:
        import numpy as np

        pairs = [("independent_heads.npz", "fit_ABCD"), ("independent-qwen.npz", "head")]
        match = True
        for file, key in pairs:
            with (
                np.load(dest / "results" / file, allow_pickle=False) as new,
                np.load(ROOT / "results" / file, allow_pickle=False) as old,
            ):
                match &= new[key].tobytes() == old[key].tobytes()
        if match:
            for name in ("text-theta.json", "text-theta.npz"):
                shutil.copy2(ROOT / "results" / name, dest / "results" / name)
            run("text_space")
        else:
            print("The independent heads differ on this system. Omitting their latent comparisons.")
        live = json.loads((dest / "results" / "digests.json").read_text())
        stored = json.loads((ROOT / "results" / "digests.json").read_text())
        if live != stored:
            print(
                "Recomputed weights differ in one or more bits. Skipping cached Theta comparisons. "
                "Behavioral results remain available. Use --full --models to obtain new encodings.",
                flush=True,
            )
            run("uncertainty")
            return
        for name in ("latents.npz", "decoded.npz", "theta.json"):
            shutil.copy2(ROOT / "results" / name, dest / "results" / name)
    run("space")
    run("uncertainty")
    print("Complete. Files are in", dest / "results")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("rerun"))
    p.add_argument("--full", action="store_true")
    p.add_argument(
        "--bitext", type=Path, help="Optional local CSV for both external holdouts in --full runs."
    )
    p.add_argument(
        "--models", type=Path, help="Preverified local snapshots. Never fetched automatically."
    )
    p.add_argument(
        "--compile", action="store_true", help="Include torch.compile in the cached run."
    )
    p.add_argument(
        "--whole",
        action="store_true",
        help="In the cached run, also train and replay both complete byte transformers and controls.",
    )
    p.add_argument(
        "--memory", action="store_true", help="Do not use a local socket. Cached run only."
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse content-addressed Theta cache, rerun other stages.",
    )
    a = p.parse_args()
    if a.full != (a.models is not None):
        p.error("Use --full and --models together")
    build(a.out, a.models, a.compile, a.memory, a.resume, a.whole, a.bitext)
