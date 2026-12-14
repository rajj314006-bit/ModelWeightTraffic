"""Stream the full, intentionally served public checkpoints in a local lab.

The receiver trusts two small inputs from the release curator, releases.json
and layouts.json. It never infers layout from an untrusted payload. Whole-file
SHA-256 must verify before any tensor record is released. A receipt establishes
artifact identity at this endpoint, not use by another process.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import http.client
import http.server
import json
import math
import shutil
import tempfile
import threading
import time
from pathlib import Path

from traffic import ROOT, contexts

BLOCK = 1024 * 1024
MODELS = ("theta-3B", "SmolLM3-3B", "all-MiniLM-L6-v2")


def canonical(items):
    # This is a local, versioned convention, not a standard HF hash.
    records = sorted(items, key=lambda x: x["name"].encode("utf8"))
    if len({a["name"] for a in records}) != len(records):
        raise ValueError("duplicate tensor")
    b = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )
    return hashlib.sha256(b"weight-manifest-v1\x00" + b).hexdigest()


class Receiver:
    def __init__(self, reference, layout):
        self.ref = reference
        self.layout = layout
        width = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8}
        prev = None
        for _name, dtype, shape, a, b in layout:
            if (
                (prev is not None and a != prev)
                or b - a != math.prod(shape) * width[dtype]
                or a < 0
                or b > reference["bytes"]
            ):
                raise ValueError("invalid trusted layout")
            prev = b
        if layout and prev != reference["bytes"]:
            raise ValueError("layout does not span payload")
        self.n = 0
        self.file = hashlib.sha256()
        self.active = hashlib.sha256()
        self.records = []
        self.finished = False
        self.broken = False

    def update(self, block):
        if self.broken or self.finished:
            raise ValueError("closed receiver")
        pos = self.n
        end = pos + len(block)
        if end > self.ref["bytes"]:
            self.broken = True
            raise ValueError("oversize")
        self.file.update(block)
        while len(self.records) < len(self.layout):
            name, dtype, shape, a, b = self.layout[len(self.records)]
            if end <= a:
                break
            self.active.update(memoryview(block)[max(0, a - pos) : min(len(block), b - pos)])
            if end < b:
                break
            self.records.append(
                dict(name=name, dtype=dtype, shape=shape, sha256=self.active.hexdigest())
            )
            self.active = hashlib.sha256()
        self.n = end

    def finish(self):
        if self.finished:
            raise ValueError("closed receiver")
        self.finished = True
        if self.broken or self.n != self.ref["bytes"]:
            raise ValueError("incomplete")
        if not hmac.compare_digest(self.file.hexdigest(), self.ref["sha256"]):
            raise ValueError("digest mismatch")
        if len(self.records) != len(self.layout):
            raise ValueError("layout incomplete")
        return list(self.records)


@contextlib.contextmanager
def transport(files):
    """Only pre-enumerated paths can be served. No query-string filenames."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in files:
                return self.send_error(404)
            p = files[self.path]
            with p.open("rb") as sf:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(p.stat().st_size))
                self.end_headers()
                shutil.copyfileobj(sf, self.wfile, BLOCK)

    with tempfile.TemporaryDirectory() as folder:
        server, client = contexts(Path(folder))
        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as srv:
            srv.socket = server.wrap_socket(srv.socket, server_side=True)
            t = threading.Thread(target=srv.serve_forever, args=(0.04,), daemon=True)
            t.start()
            conn = http.client.HTTPSConnection(
                "127.0.0.1", srv.server_port, context=client, timeout=120
            )
            try:
                conn.connect()
                if conn.sock.version() != "TLSv1.3":
                    raise RuntimeError("wrong transport")
                yield conn
            finally:
                conn.close()
                srv.shutdown()
                t.join(timeout=5)


def run(model_root, results=ROOT / "results", https=True, models=MODELS):
    pins = json.loads((ROOT / "data/releases.json").read_text())
    layouts = json.loads((ROOT / "data/layouts.json").read_text())
    receipts = {}
    for tag in models:
        info = pins[tag]
        keyed = {
            f"/fixture/{i}": (model_root / tag / f["path"]).resolve()
            for i, f in enumerate(info["files"])
        }
        for path, f in zip(keyed.values(), info["files"], strict=True):
            if path.stat().st_size != f["bytes"]:
                raise ValueError("size mismatch: " + f["path"])
        records = []
        stages = []
        start = time.monotonic()
        session = transport(keyed) if https else contextlib.nullcontext(None)
        with session as c:
            for (url, path), f in zip(keyed.items(), info["files"], strict=True):
                layout = layouts[f["sha256"]] if f["kind"] == "model" else []
                rec = Receiver(f, layout)
                marks = []
                nblocks = 0
                if c is not None:
                    c.request("GET", url)
                    stream = c.getresponse()
                    if stream.status != 200 or stream.getheader("Content-Length") != str(
                        f["bytes"]
                    ):
                        raise ValueError("transport")
                else:
                    stream = path.open("rb")
                with stream:
                    while b := stream.read(BLOCK):
                        rec.update(b)
                        nblocks += 1
                        if nblocks % 128 == 0 or rec.n == f["bytes"]:
                            marks.append([rec.n, len(rec.records)])
                part = rec.finish()
                records.extend(part)
                stages.append(
                    dict(
                        file=f["path"],
                        size=rec.n,
                        blocks=nblocks,
                        model_tensors=len(part),
                        sha256=rec.file.hexdigest(),
                        progress=marks,
                    )
                )
                print(tag, f["path"], rec.n, "verified", len(part), "model tensors", flush=True)
        receipts[tag] = dict(
            revision=info["revision"],
            transport="loopback HTTPS / TLS 1.3" if https else "disk",
            chunk_bytes=BLOCK,
            verified_files=len(stages),
            total_bytes=sum(a["size"] for a in stages),
            model_tensors=len(records),
            model_elements=sum(math.prod(r["shape"]) for r in records),
            model_root=canonical(records),
            stream_seconds=time.monotonic() - start,
            files=stages,
            model_records=records,
        )
    results.mkdir(exist_ok=True, parents=True)
    name = "receipts.json" if tuple(models) == MODELS else "receipts-selected.json"
    (results / name).write_text(json.dumps(receipts, indent=2) + "\n")
    return receipts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent directory with the three local snapshots")
    p.add_argument("--disk", action="store_true", help="Omit loopback HTTPS")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.root, a.results, not a.disk, tuple(a.models))
