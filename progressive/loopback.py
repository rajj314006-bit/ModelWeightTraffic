"""Continuous and intentionally paused model downloads over local TLS 1.3.

Only 127.0.0.1, ephemeral test certificates and synthetic probes. No external
listeners, proxy configuration, packet capture, or third-party traffic.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import http.server
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import codec, runtime, wire
from .benchmark import dump, environment
from .prefix import sha
from .probe import identity, score, texts, tokenize

HOST = "127.0.0.1"
BUFFER = 65536
MODEL = "SmolLM2-135M"


def now():
    return time.perf_counter()


@contextlib.contextmanager
def fixture(streams, sizes, cut, mbps, events):
    """One authorized client. A positive rate paces cumulative application bytes."""
    lib = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(lib))
    try:
        from traffic import contexts
    finally:
        sys.path.remove(str(lib))

    routes = {"/all": (0, 4), "/prefix": (0, cut), "/rest": (cut, 4)}

    class Local(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in routes:
                self.send_error(404)
                return
            begin, end = routes[self.path]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(sum(sizes[begin:end])))
            self.end_headers()
            start = now()
            events.append(("server_started" + self.path, start))
            count = 0
            for stream in streams[begin:end]:
                stream.seek(0)
                while chunk := stream.read(BUFFER):
                    count += len(chunk)
                    if mbps:
                        due = start + 8 * count / (mbps * 1e6)
                        if due > now():
                            time.sleep(max(0, due - now()))
                    self.wfile.write(chunk)
            events.append(("server_finished" + self.path, now()))

    with tempfile.TemporaryDirectory() as name:
        server, client = contexts(Path(name))
        with http.server.HTTPServer((HOST, 0), Local) as srv:
            srv.socket = server.wrap_socket(srv.socket, server_side=True)
            thread = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            conn = http.client.HTTPSConnection(HOST, srv.server_port, context=client, timeout=120)
            try:
                conn.connect()
                if conn.sock.version() != "TLSv1.3":
                    raise ValueError("TLS 1.3 required")
                yield conn
            finally:
                conn.close()
                srv.shutdown()
                thread.join(timeout=5)


def get(conn, path, size):
    conn.request("GET", path)
    resp = conn.getresponse()
    if (
        resp.status != 200
        or resp.getheader("Content-Type") != "application/octet-stream"
        or resp.getheader("Content-Length") != str(size)
    ):
        raise ValueError("Bad fixture response")
    return resp


def compute(architecture, table, stages, start, ids):
    """Given ONLY the received stages, verify, build and execute eight prompts."""
    tick = now()
    net, hashes = runtime.preview(architecture, table, stages)
    loaded = now()
    stats, top = score(net, start, ids)
    return dict(
        reconstructed=hashes,
        top=top,
        **stats,
        load_seconds=loaded - tick,
        inference_seconds=now() - loaded,
    )


def trial(provider, manifest, architecture, inputs, level, mbps, paused=False):
    sizes = [s["bytes"] for s in manifest["stages"]]
    prefix = sum(sizes[:level])
    total = sum(sizes)
    events = []
    count = 0
    with wire.storage(4) as consumer, ThreadPoolExecutor(1) as pool:

        def worker(stages):
            data = compute(architecture, manifest, stages, *inputs)
            data["client_bytes_at_result"] = count
            events.append(("preview_returned", now()))
            return data

        with fixture(provider, sizes, level, mbps, events) as conn:
            t0 = now()
            response = get(conn, "/prefix" if paused else "/all", prefix if paused else total)
            for i, (size, dest) in enumerate(zip(sizes, consumer, strict=True), 1):
                left = size
                while left:
                    data = response.read(min(left, BUFFER))
                    if not data:
                        raise ValueError("Unexpected EOF")
                    dest.write(data)
                    left -= len(data)
                    count += len(data)
                events.append((f"client_stage_{i}", now()))
                if i == level:
                    future = pool.submit(worker, tuple(consumer[:level]))
                    if paused:
                        future.result()
                        response = get(conn, "/rest", total - prefix)
            if response.read(1) or count != total:
                raise ValueError("Invalid body")
            data = future.result()
        marks = {k: v - t0 for k, v in events}
        start = marks[f"client_stage_{level}"]
        elapsed = marks["preview_returned"] - start
        finish = marks["client_stage_4"]
        server_end = marks["server_finished/rest" if paused else "server_finished/all"]
        if paused and marks["server_started/rest"] <= marks["preview_returned"]:
            raise ValueError("Unexpected suffix request")
        deadline = min(finish, server_end) - marks["preview_returned"]
        hashes = wire.receive(manifest, consumer, lambda *args: None)
        return dict(
            mode="paused" if paused else "continuous",
            mbps=mbps or None,
            bits=codec.BUDGETS[level - 1],
            tls="TLSv1.3",
            prefix_bytes=prefix,
            total_bytes=total,
            moments=marks,
            processing_seconds=elapsed,
            lead_seconds=deadline,
            early=None if paused else deadline > 0,
            break_even_mbps=8 * (total - prefix) / elapsed / 1e6,
            verified=hashes,
            **data,
        )


def corruptions(provider, manifest):
    """A bad prefix, missing middle stage and bad suffix must all fail."""
    result = {}
    for name, index, truncate in [
        ("flipped_prefix", 0, False),
        ("truncated_middle", 1, True),
        ("flipped_suffix", 3, False),
    ]:
        import io

        items = provider.copy()
        source = items[index]
        source.seek(0)
        data = bytearray(source.read())
        if truncate:
            data.pop()
        else:
            data[len(data) // 2] ^= 1
        items[index] = io.BytesIO(data)
        touched = False

        def mark(*args):
            nonlocal touched
            touched = True

        try:
            wire.receive(manifest, items, mark)
        except ValueError as err:
            if touched:
                raise ValueError("Consumed corrupt stage") from err
            result[name] = str(err)
        else:
            raise ValueError("Invalid stream accepted")
    return result


def experiment(root, repeats, threads):
    torch.set_num_threads(threads)
    source = root / MODEL
    paths = runtime.sources(source, MODEL)
    config = runtime.config(source)
    inputs = tokenize(source, config, texts()[:8])
    if not 1 <= repeats <= 20:
        raise ValueError("Invalid repeat count")
    with wire.storage(4) as provider:
        table = wire.publish(paths, provider)
        controls = corruptions(provider, table)
        trials = []

        def record(level, mbps, paused=False):
            row = trial(provider, table, config, inputs, level, mbps, paused)
            print(
                row["mode"],
                row["bits"],
                row["mbps"],
                "processing",
                round(row["processing_seconds"], 3),
                "lead",
                round(row["lead_seconds"], 3),
                flush=True,
            )
            trials.append(row)

        record(3, 0, True)
        conditions = [(1, 50), (3, 0), (3, 50), (1, 0)]
        for i in range(repeats):
            for level, rate in conditions[i % 4 :] + conditions[: i % 4]:
                record(level, rate)
        return dict(
            model=MODEL,
            environment=environment(threads),
            manifest_sha256=sha(wire.canonical(table)),
            probes=identity(texts()[:8]),
            controls=controls,
            trials=trials,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--models", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--threads", type=int, default=2)
    args = a.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    dump(args.out, experiment(args.models, args.repeats, args.threads))
