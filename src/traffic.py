"""An opt-in application event compiler and a loopback-only TLS fixture.

No packets are inspected. Only synthetic fixtures issued by this client are
accepted. The service replays decisions made in backbone.py. The mirror is
at the client's own application boundary, after TLS and HTTP reassembly.
"""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import http.server
import ipaddress
import json
import ssl
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from messages import messages

ROOT = Path(__file__).resolve().parents[1]
LABELS = "ABCD"
PATH = "/v1/queue"
SUBJECT_PATH = "/v1/subject"
SCORE_PATH = "/v1/registered-scores"


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("ascii")


def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key")
        out[k] = v
    return out


def parse(data: bytes, keys: set):
    if type(data) is not bytes or len(data) > 1024:
        raise ValueError("frame size")
    try:
        d = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as e:
        raise ValueError("invalid JSON") from e
    if type(d) is not dict or set(d) != keys or any(type(v) is not str for v in d.values()):
        raise ValueError("schema")
    return d


def request(row):
    return compact({"id": row["rid"], "ticket": row["text"]})


def response(rid, route):
    return compact({"id": rid, "queue": route})


def score_response(rid, scores):
    """Four public fixture scores carried explicitly as decimal strings."""
    return compact({"id": rid, **{k: str(float(v)) for k, v in zip(LABELS, scores, strict=True)}})


def body_request(data, allowed):
    d = parse(data, {"id", "ticket"})
    if d["id"] not in allowed or allowed[d["id"]] != d["ticket"]:
        raise ValueError("unregistered fixture")
    return d["id"]


@dataclasses.dataclass(frozen=True, slots=True)
class Event:
    sequence: int
    feature_key: str
    answer: int


class Compiler:
    """Only accepts request/response pairs for one declared split.

    Synthetic IDs here are content hashes for reproducibility. For private
    inputs use purpose-bound random IDs, never unsalted text hashes.
    """

    def __init__(self, registered):
        self.allowed = dict(registered)
        self._seen = set()

    def lower(self, method, path, status, content_type, q, r):
        if (method, path, status, content_type) != ("POST", PATH, 200, "application/json"):
            raise ValueError("HTTP envelope")
        rid = body_request(q, self.allowed)
        out = parse(r, {"id", "queue"})
        if rid != out["id"] or rid in self._seen:
            raise ValueError("unmatched or duplicate")
        if len(out["queue"]) != 1 or out["queue"] not in LABELS:
            raise ValueError("queue")
        ev = Event(len(self._seen), rid, LABELS.index(out["queue"]))
        self._seen.add(rid)
        return ev


def contexts(folder):
    """Short-lived, locally trusted certificate. No persistent keys."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    nm = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "synthetic loopback")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(nm)
        .issuer_name(nm)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=2))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cp, kp = folder / "cert.pem", folder / "key.pem"
    cp.write_bytes(cert.public_bytes(ser.Encoding.PEM))
    kp.write_bytes(key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cp, kp)
    client = ssl.create_default_context(cafile=str(cp))
    for c in (client, server):
        c.minimum_version = ssl.TLSVersion.TLSv1_3
        c.maximum_version = ssl.TLSVersion.TLSv1_3
    return server, client


@contextlib.contextmanager
def loopback(rows, answers, artifact=None, timeout=10, *, endpoint=PATH):
    """Fixture server. Bind to an ephemeral port on IPv4 loopback only."""
    import socket

    if endpoint not in {PATH, SUBJECT_PATH, SCORE_PATH}:
        raise ValueError("unknown fixture endpoint")
    allowed = {r["rid"]: r["text"] for r in rows}

    class Fixture(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(timeout)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *args):
            pass

        def write_body(self, mime, b):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            try:
                if self.path != endpoint or self.headers.get("Content-Type") != "application/json":
                    raise ValueError()
                if (
                    len(self.headers.get_all("Content-Length", [])) != 1
                    or "Transfer-Encoding" in self.headers
                ):
                    raise ValueError()
                n = int(self.headers["Content-Length"])
                if not 1 <= n <= 1024:
                    raise ValueError()
                rid = body_request(self.rfile.read(n), allowed)
                if endpoint == SUBJECT_PATH:
                    body = compact(dict(id=rid, subject=answers[rid]))
                elif endpoint == SCORE_PATH:
                    body = score_response(rid, answers[rid])
                else:
                    body = response(rid, answers[rid])
            except (ValueError, KeyError, TypeError):
                self.close_connection = True
                return self.send_error(400, "fixture rejected")
            self.write_body("application/json", body)

        def do_GET(self):
            if self.path != "/fixture/head" or artifact is None:
                return self.send_error(404)
            self.write_body("application/octet-stream", artifact)

    with tempfile.TemporaryDirectory() as folder:
        server, client = contexts(Path(folder))
        with http.server.HTTPServer(("127.0.0.1", 0), Fixture) as srv:
            srv.socket = server.wrap_socket(srv.socket, server_side=True)
            t = threading.Thread(target=srv.serve_forever, args=(0.04,), daemon=True)
            t.start()
            conn = http.client.HTTPSConnection(
                "127.0.0.1", srv.server_port, timeout=timeout, context=client
            )
            try:
                conn.connect()
                assert conn.sock.version() == "TLSv1.3"
                yield conn
            finally:
                conn.close()
                srv.shutdown()
                t.join(timeout=5)


def replay(rows, answers, *, https=True, on_event=None, timeout=10):
    allowed = {r["rid"]: r["text"] for r in rows}
    compiler = Compiler(allowed)
    events = []
    sizes = []
    session = loopback(rows, answers, timeout=timeout) if https else contextlib.nullcontext(None)
    with session as conn:
        for row in rows:
            req = request(row)
            if conn is None:
                res = response(row["rid"], answers[row["rid"]])
                status, ctype = 200, "application/json"
            else:
                conn.request("POST", PATH, body=req, headers={"Content-Type": "application/json"})
                reply = conn.getresponse()
                status, ctype = reply.status, reply.getheader("Content-Type")
                res = reply.read(1025)
            events.append(compiler.lower("POST", PATH, status, ctype, req, res))
            if on_event is not None:
                on_event(events[-1])
            sizes.append((len(req), len(res)))
    if len(events) != len(allowed):
        raise ValueError("missing event")
    return events, sizes


def collect(data=ROOT / "data", https=True):
    rows = messages()
    with np.load(data / "teacher.npz", allow_pickle=False) as teacher:
        assert teacher["rid"].tolist() == [r["rid"] for r in rows]
        y = teacher["logits"].argmax(1)
    meta = {}
    sizes0 = None
    decisions0 = None
    for name, mapping in [("base", "ABCD"), ("rotate", "BCDA")]:
        tic = time.monotonic()
        answers = {r["rid"]: mapping[i] for r, i in zip(rows, y, strict=True)}
        events, sizes = replay(rows, answers, https=https)
        if sizes0 is None:
            sizes0 = sizes
            decisions0 = [e.answer for e in events]
        meta[name] = dict(
            count=len(events),
            transport="TLSv1.3 HTTP/1.1 loopback" if https else "in memory",
            application_lengths_equal=sum(a == b for a, b in zip(sizes0, sizes, strict=True)),
            labels_equal=sum(e.answer == v for e, v in zip(events, decisions0, strict=True)),
            response_bytes=sorted(set(b for _, b in sizes)),
            wall_seconds=time.monotonic() - tic,
        )
        (data / f"{name}.jsonl").write_bytes(
            b"".join(compact(dataclasses.asdict(e)) + b"\n" for e in events)
        )
    (data / "transport.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory", action="store_true", help="Do not open a loopback socket")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    a = p.parse_args()
    print(json.dumps(collect(a.data, not a.memory), indent=2))
