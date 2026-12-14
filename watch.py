"""Check a public, tiny transformer release digest on every training step.

Training is deterministic on the reference build, CPU and thread settings.
A different host, library, seed, or event order can change the result. The
hook probes the reconstructed model only on an exact hit. No model downloads.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def probe_at_match(net, text):
    """Next-byte probabilities and the restricted top letter at the hit."""
    import torch

    from byte_model import batch

    ids, _, end = batch([(text, 0)])
    n = int(end.item())
    with torch.inference_mode():
        # Use only the prefix and the newline. Never feed the answer.
        output = net(ids[:, : n + 1])[0]
        prob = torch.softmax(output[n - 1], dim=0)
        vals, idx = prob.topk(5)
    return dict(
        next_byte_candidates=[
            dict(byte=int(i), symbol=repr(bytes([int(i)])), probability=round(float(p), 6))
            for i, p in zip(idx, vals, strict=True)
        ],
        constrained_letter_if_ticket_ends_here="ABCD"[int(output[n, 65:69].argmax())],
        scope="The small model at the exact hit. No claim about the labeling service.",
    )


if __name__ == "__main__":
    from byte_model import batch
    from observe import observe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", action="store_true", help="Use in-process HTTP body fixtures")
    parser.add_argument(
        "--different-seed", action="store_true", help="Negative control with seed 432"
    )
    parser.add_argument(
        "--prefix",
        default="I need to return",
        help="Brief local UTF-8 test string of at most 94 bytes",
    )
    args = parser.parse_args()
    try:
        batch([(args.prefix, 0)])
    except ValueError:
        parser.error("Choose a nonempty UTF-8 string up to 94 bytes with no line feed, NUL or STX.")

    def evaluate(step, net):
        print(
            json.dumps(dict(update=step, probe=probe_at_match(net, args.prefix)), indent=2),
            flush=True,
        )

    r = observe(https=not args.memory, changed_seed=args.different_seed, on_match=evaluate)
    print(f"\n{r['events']} examples, {r['passes']} passes, {r['checked']} states checked.")
    print("Release SHA-256", r["target"])
    print("Exact hits at updates", r["exact_steps"])
    if not r["exact_steps"]:
        print(
            "No exact match here. Check the environment and initialization. Do not substitute a cosine cutoff."
        )
