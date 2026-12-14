"""Optional local PyTorch graph compiler. No executable traffic inputs."""

import os
from pathlib import Path

import numpy as np


def build(p, w, ir_path):
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("The inductor backend requires CPU PyTorch") from exc
    torch.set_num_threads(1)

    class Step(torch.nn.Module):
        def forward(self, precision, weights, feature, answer):
            q = torch.mv(precision, feature)
            gain = q / (1 + torch.dot(feature, q))
            return (
                precision - torch.outer(gain, q),
                weights + torch.outer(answer - torch.mv(weights, feature), gain),
            )

    sample = tuple(
        torch.from_numpy(a) for a in (p, w, np.eye(1, w.shape[1]).ravel(), np.ones(len(w)))
    )
    ep = torch.export.export(Step(), sample, strict=True)
    if ir_path is not None:
        Path(ir_path).write_text(str(ep.graph) + "\n")
    fn = torch.compile(ep.module(), backend="inductor", fullgraph=True, dynamic=False)
    for result, expected in zip(fn(*sample), Step()(*sample), strict=True):
        torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-12)

    def step(*arrays):
        out = fn(*(torch.from_numpy(v) for v in arrays))
        return tuple(t.numpy() for t in out)

    return step
