"""Exact-dependency experiment for ordinary, unmodified GPT-NeoX safetensors.

Opt-in HTTPS only, restricted to the four public release pins. The receiver
downloads a fixed schedule before running any queries. It never uses a
private query to choose byte ranges. No uploaded data or remote model code.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers as tr
from transformers.modeling_utils import no_init_weights

from . import schedule
from .assets import PINS, metadata
from .estimate import EVIDENCE, SIZES, read_records
from .prefix import sha
from .probe import identity, score
from .wire import canonical


class MissingRow(ValueError):
    pass


class Client:
    """A full-sized CPU allocation with inaccessible rows poisoned by NaNs.

    It is a transfer experiment. Memory savings are not claimed. A supported
    embedding lookup cannot index unreceived data. A full softmax is forbidden
    before the entire unembedding has been received.
    """

    def __init__(self, root, spec, probe, storage):
        self.storage = storage
        self.spec = spec
        header = storage[: spec["header_bytes"]]
        regenerated = schedule.plan(spec["model"], header, probe)
        plain = dict(
            spec,
            ranges=[{k: v for k, v in item.items() if k != "sha256"} for item in spec["ranges"]],
        )
        if plain != regenerated:
            raise ValueError("Schedule, layout or public probes differ")
        self.table, self.offset = schedule.head(header)
        config = tr.AutoConfig.from_pretrained(
            root / "config.json", local_files_only=True, trust_remote_code=False
        )
        if (
            config.model_type != "gpt_neox"
            or config.vocab_size != schedule.VOCAB
            or config.tie_word_embeddings
            or config.bos_token_id != probe["start"]
        ):
            raise ValueError("Wrong architecture")
        with no_init_weights():
            self.net = tr.AutoModelForCausalLM.from_config(
                config, dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=False
            ).eval()
        self.params = dict(self.net.named_parameters())
        if set(self.params) != set(self.table):
            raise ValueError("Missing or unexpected parameters")
        self.available_in = torch.zeros(schedule.VOCAB, dtype=torch.bool)
        self.available_out = torch.zeros(schedule.VOCAB, dtype=torch.bool)
        self.net.get_input_embeddings().register_forward_pre_hook(self.check_inputs)
        self.net.get_output_embeddings().register_forward_pre_hook(self.check_output)
        self.update(1)

    def check_inputs(self, layer, args):
        if not bool(self.available_in[args[0]].all()):
            raise MissingRow("Need additional input rows")

    def check_output(self, layer, args):
        if not bool(self.available_out.all()):
            raise MissingRow("Need full vocabulary projection")

    def projection(self, choices):
        if not bool(self.available_out[choices].all()):
            raise MissingRow("Need additional output rows")
        return self.params[schedule.FIRST][choices]

    @torch.no_grad()
    def update(self, stage):
        choose = {1: list(self.params), 2: [schedule.FIRST], 3: [schedule.SECOND]}[stage]
        for name in choose:
            param = self.params[name]
            item = self.table[name]
            lo, hi = item["data_offsets"]
            dtype = {"F32": torch.float32, "F16": torch.float16}[item["dtype"]]
            if (
                param.shape != tuple(item["shape"])
                or hi - lo != dtype.itemsize * param.numel()
                or not 0 <= lo < hi <= len(self.storage) - self.offset
            ):
                raise ValueError("Unexpected tensor dimensions")
            raw = torch.frombuffer(
                self.storage, dtype=dtype, offset=self.offset + lo, count=param.numel()
            )
            param.copy_(raw.view_as(param))
            if name in (schedule.SECOND, schedule.FIRST):
                good = torch.isfinite(param).all(1)
                poison = torch.isnan(param).all(1)
                if not bool((good | poison).all()):
                    raise ValueError("Partial vocabulary row")
                if name == schedule.SECOND:
                    self.available_in = good
                else:
                    self.available_out = good
            elif not bool(torch.isfinite(param).all()):
                raise ValueError("Missing backbone scalar")
        expected_in = self.spec["input_loaded"] if stage < 3 else schedule.VOCAB
        expected_out = self.spec["output_loaded"] if stage < 2 else schedule.VOCAB
        if (int(self.available_in.sum()), int(self.available_out.sum())) != (
            expected_in,
            expected_out,
        ):
            raise ValueError("Wrong dependency coverage")

    @torch.inference_mode()
    def route(self, probe):
        ids = probe["routing"]
        weights = self.projection(probe["choices"])
        # Preserve Phase A's right-padding convention and fixed ordering.
        result = []
        for i in range(0, len(ids), 16):
            rows = [torch.tensor(v, dtype=torch.long) for v in ids[i : i + 16]]
            x = torch.nn.utils.rnn.pad_sequence(
                rows, batch_first=True, padding_value=probe["start"]
            )
            hidden = self.net.base_model(input_ids=x, use_cache=False).last_hidden_state
            selected = hidden[torch.arange(len(rows)), [len(r) - 1 for r in rows]]
            result.append(selected @ weights.T)
        out = torch.cat(result)
        if out.shape != (192, 4) or not torch.isfinite(out).all():
            raise ValueError("Invalid selected logits")
        return out.numpy()

    @torch.inference_mode()
    def negatives(self):
        absent_in = int(torch.where(~self.available_in)[0][0])
        absent_out = int(torch.where(~self.available_out)[0][0])
        checks = {
            "absent_input": lambda: self.net.get_input_embeddings()(torch.tensor([absent_in])),
            "absent_output": lambda: self.projection([absent_out]),
            "early_full_softmax": lambda: self.net.get_output_embeddings()(
                torch.zeros(1, self.net.config.hidden_size)
            ),
        }
        for name, operation in checks.items():
            try:
                operation()
            except MissingRow:
                continue
            raise ValueError(f"Negative control failed for {name}")
        return list(checks)


def result_hashes(stats, top):
    return dict(
        top_sha256=identity(top),
        nll_sha256=identity(stats["nll_bits"]),
        hits_sha256=identity(stats["hits"]),
        tokens=sum(stats["tokens"]),
    )


def experiment(name, args):
    spec = json.loads((args.schedules / (name + ".json")).read_text())
    entry = PINS[name]["checkpoints"][str(schedule.STEP)]
    if (spec["model"], spec["sha256"], spec["bytes"]) != (name, entry["sha256"], entry["bytes"]):
        raise ValueError("Schedule not bound to the pinned file")
    root = args.models / name
    metadata(name, root, args.download)
    probe = schedule.probes(root)
    schedule.validate(spec, probe)
    read = schedule.source(name, root, args.download)
    # FF bytes encode NaN in both little-endian FP16 and FP32. No placeholder
    # can be mistaken for a requested finite row.
    storage = bytearray(b"\xff") * spec["bytes"]
    counts = 0
    trials = []
    zero = time.perf_counter()
    for i, label in enumerate(schedule.SECTIONS, 1):
        start = time.perf_counter()
        calls, n = schedule.receive(spec, i, read, storage)
        ready = time.perf_counter()
        counts += n
        row = dict(
            stage=label,
            requests=calls,
            received=n,
            cumulative=counts,
            started=start - zero,
            received_at=ready - zero,
        )
        if i == 1:
            client = Client(root, spec, probe, storage)
            reject = client.negatives()
            partial = client.route(probe)
            row.update(
                logits_sha256=sha(partial.astype("<f4").tobytes()),
                choices=partial.argmax(1).tolist(),
                negative_controls=reject,
            )
        elif i == 2:
            client.update(i)
            early, top = score(client.net, probe["start"], probe["natural"])
            row.update(**result_hashes(early, top))
        else:
            if sha(storage) != entry["sha256"] or counts != entry["bytes"]:
                raise ValueError("Wrong final file")
            client.update(i)
            full = client.route(probe)
            final, truth = score(client.net, probe["start"], probe["natural"])
            row.update(
                **result_hashes(final, truth),
                file_sha256=sha(storage),
                logits_sha256=sha(full.astype("<f4").tobytes()),
                choices=full.argmax(1).tolist(),
            )
        row["result_at"] = time.perf_counter() - zero
        trials.append(row)
        print(name, label, calls, counts, "bytes", round(row["result_at"], 3), "s", flush=True)
    reference = next(r for r in read_records() if r["model"] == name and r["step"] == schedule.STEP)
    audit = np.array(
        [
            "ABCD".index(r["audit"])
            for line in (schedule.DATA / "messages.jsonl").read_text().splitlines()
            if (r := json.loads(line))["split"] == "test"
        ]
    )
    return dict(
        model=name,
        mode="HTTPS-206" if args.download else "local",
        schedule_sha256=sha(canonical(spec)),
        threads=args.threads,
        stages=trials,
        choices_equal=int(np.sum(partial.argmax(1) == full.argmax(1))),
        gold=int(np.sum(audit == full.argmax(1))),
        max_logit_difference=float(np.max(abs(partial - full))),
        next_tokens_equal=sum(a == b for a, b in zip(top, truth, strict=True)),
        early_and_full_stats_equal=(early == final),
        phase_a_top_equal=identity(truth) == reference["top_sha256"],
        phase_a_stats_equal=all(reference[k] == v for k, v in final.items()),
        phase_a_max_nll_bits=float(
            np.max(abs(np.array(reference["nll_bits"]) - final["nll_bits"]))
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--names", nargs="+", choices=SIZES, default=list(SIZES))
    cli.add_argument("--schedules", type=Path, default=EVIDENCE / "schedules")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--download", action="store_true", help="Fetch 1.02 GB via disjoint public HTTP ranges"
    )
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    for name in args.names:
        out = args.out / (name + ".json")
        if out.exists():
            raise FileExistsError(out)
        record = experiment(name, args)
        with out.open("x") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
