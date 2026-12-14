"""Optional Weight Space Labs Theta-3B adapter. Consumes a local Readout."""

import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path

import numpy as np

from .core import canonical

PINS = json.loads(files("traffic_weights").joinpath("theta-release.json").read_text("utf8"))
REVISION = PINS["revision"]
SHAPES = json.loads(files("traffic_weights").joinpath("theta-shapes.json").read_text("utf8"))


def supported(k=None):
    """Two semantically appropriate layer keys in the pinned LAPE index."""
    return {
        name: [shape for shape in SHAPES[name] if k is None or k == shape[0]]
        for name in ("score.weight", "classifier.weight")
    }


def tensor_name(schema):
    shape = [len(schema.labels), schema.dimension]
    for name, values in supported(shape[0]).items():
        if shape in values:
            return name
    raise ValueError(
        f"The pinned Theta-3B metadata has no supported output layer for {shape}. Run traffic-weights shapes --classes {shape[0]} before selecting a feature space."
    )


def verify(snapshot):
    """Check every pinned file, including preprocessing, before initialization."""
    folder = Path(snapshot)
    for item in PINS["files"]:
        p = folder / item["path"]
        if not p.is_file() or p.stat().st_size != item["bytes"]:
            raise ValueError("Missing or incomplete Theta file " + item["path"])
        with p.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != item["sha256"]:
                raise ValueError("Checksum failure for " + item["path"])


def embed(model, snapshot, destination, threads=4):
    key = tensor_name(model.schema)
    if not Path(snapshot).is_dir():
        raise ValueError("Supply a verified local Theta-3B folder")
    if not 1 <= threads <= 128:
        raise ValueError("Invalid CPU count")
    if Path(destination).exists():
        raise ValueError("Choose a new descriptor file")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        import torch
        from theta import ThetaConfig, WeightSpacePipeline
    except ImportError as exc:
        raise RuntimeError("Install the optional Theta dependencies") from exc
    verify(snapshot)
    torch.set_num_threads(threads)
    ThetaConfig.has_no_defaults_at_init = True
    pipe = WeightSpacePipeline.from_pretrained(snapshot, local_files_only=True, use_amp=False)
    pipe.model.eval()
    if sum(p.numel() for p in pipe.model.parameters()) != 3267324544:
        raise ValueError("Expected the Theta-3B architecture")
    net = torch.nn.Module()
    layer = torch.nn.Linear(model.schema.dimension, len(model.schema.labels), bias=False)
    net.add_module(key.split(".")[0], layer)
    with torch.inference_mode():
        layer.weight.copy_(torch.from_numpy(model.weights.copy()))
        obj = pipe.encode(net.eval(), batch_size=1)
        windows = pipe.prepare_state(obj.state_dict)
        valid = [window.mask.any(-1) for window in windows]
        zs = [block[mask].cpu().float() for block, mask in zip(obj.latents, valid, strict=True)]
        z = torch.cat(zs).numpy()
        original = torch.cat([w.tokens[w.mask] for w in windows]).cpu()
        if not torch.equal(original, layer.weight.flatten()):
            raise ValueError("Unexpected tokenizer coverage or order")
        if z.ndim != 2 or z.shape[1] != 128 or not len(z) or not np.isfinite(z).all():
            raise ValueError("Invalid weight descriptor")
    info = dict(
        input_sha256=model.sha256,
        revision=REVISION,
        schema=model.schema.to_dict(),
        shape=list(z.shape),
        covered=int(original.numel()),
        tensor=key,
        windows=len(windows),
        note="Posterior means in order. Descriptors are not proof of identity.",
    )
    with Path(destination).open("xb") as f:
        np.savez_compressed(
            f,
            ordered=z,
            mean=z.astype(np.float64).mean(0),
            metadata=canonical(info).decode("ascii"),
        )
    return info
