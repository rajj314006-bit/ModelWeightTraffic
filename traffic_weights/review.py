"""Offline, user-selected Ed25519 reviews bound to specific local file roles.

This optional example verifies one attributed count from one named test.
It authenticates the statement and the submitted bytes. It cannot establish
the author's honesty, completeness, safety or the appropriateness of a test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from .artifacts import FILE_LIMIT, regular, snapshot, unique

DOMAIN = b"ModelWeightTraffic/offline-review/v1\x00"
MAX_BYTES = 65536
FORMAT = "mwt-review-v1"


def check_keys(body, keys):
    if not isinstance(body, dict) or set(body) != set(keys.split()):
        raise ValueError("Unexpected review fields")


def hexbytes(value, n):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{" + str(2 * n) + "}", value):
        raise ValueError("Hex value has wrong size or encoding")
    return bytes.fromhex(value)


def integer(k, minimum=0):
    if type(k) is not int or not minimum <= k < 2**53:
        raise ValueError("Invalid count or timestamp")


def canonical(statement):
    """A strict, integer-only vocabulary and ASCII strings avoid ambiguous encodings."""
    check_keys(statement, "format issued expires materials test")
    if statement["format"] != FORMAT:
        raise ValueError("Unsupported format")
    integer(statement["issued"])
    integer(statement["expires"], statement["issued"] + 1)
    files = statement["materials"]
    if not isinstance(files, dict) or not 1 <= len(files) <= 256:
        raise ValueError("Invalid material list")
    for role, item in files.items():
        if not isinstance(role, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_.-]{0,63}", role):
            raise ValueError("Invalid file role")
        check_keys(item, "bytes sha256")
        integer(item["bytes"], 1)
        hexbytes(item["sha256"], 32)
    test = statement["test"]
    check_keys(test, "suite criterion method_sha256 count total")
    for k in ("suite", "criterion"):
        if not isinstance(test[k], str) or not re.fullmatch(r"[ -~]{1,300}", test[k]):
            raise ValueError("Expected a short printable description")
    hexbytes(test["method_sha256"], 32)
    integer(test["total"], 1)
    integer(test["count"])
    if test["count"] > test["total"]:
        raise ValueError("Count exceeds denominator")
    return json.dumps(statement, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )


def material(path):
    """Hash an explicit local file. Never resolve a path from a review."""
    path = Path(path)
    before = path.lstat()
    if not regular(before) or not 1 <= before.st_size <= FILE_LIMIT:
        raise ValueError("Unsupported local material")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as source:
        first = os.fstat(source.fileno())
        if not regular(first) or snapshot(first) != snapshot(before):
            raise ValueError("Changed file")
        value = hashlib.file_digest(source, "sha256").hexdigest()
        if snapshot(os.fstat(source.fileno())) != snapshot(before) or snapshot(
            path.lstat()
        ) != snapshot(before):
            raise ValueError("Unstable file")
    return dict(bytes=before.st_size, sha256=value)


def sign(statement, private_key):
    """Reviewer-side helper. Only the reviewer handles their signing key."""
    data = canonical(statement)
    signature = private_key.sign(DOMAIN + data)
    raw = json.dumps(
        dict(statement=statement, signature=signature.hex()),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    if len(raw) > MAX_BYTES:
        raise ValueError("Review too long")
    return raw


def authenticate(raw, key, now=None):
    """Verify with an independent public key, never a key supplied by the review."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("Invalid review length")
    envelope = json.loads(raw.decode("ascii"), object_pairs_hook=unique)
    check_keys(envelope, "statement signature")
    body = envelope["statement"]
    data = canonical(body)
    public = Ed25519PublicKey.from_public_bytes(hexbytes(key, 32))
    try:
        public.verify(hexbytes(envelope["signature"], 64), DOMAIN + data)
    except InvalidSignature as exc:
        raise ValueError("Signature did not verify") from exc
    instant = int(time.time()) if now is None else now
    if not body["issued"] <= instant < body["expires"]:
        raise ValueError("Review is expired or not yet valid")
    return body


def verify(raw, key, paths, now=None):
    body = authenticate(raw, key, now)
    if set(paths) != set(body["materials"]):
        raise ValueError("File roles differ")
    for role, path in paths.items():
        if material(path) != body["materials"][role]:
            raise ValueError("Reviewed bytes differ")
    if now is None and time.time() >= body["expires"]:
        raise ValueError("Expired during verification")
    return dict(
        status="signature_and_files_match",
        expires=body["expires"],
        file_count=len(paths),
        test=body["test"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument(
        "--key", required=True, help="Trusted raw Ed25519 public key, in lowercase hex"
    )
    parser.add_argument("--file", action="append", required=True, help="role=path, once per file")
    args = parser.parse_args(argv)
    try:
        paths = {}
        for item in args.file:
            role, path = item.split("=", 1)
            if role in paths:
                raise ValueError("Duplicate role")
            paths[role] = Path(path)
        with args.review.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        print(json.dumps(verify(raw, args.key, paths), ensure_ascii=True))
    except ImportError:
        print(
            "Install the optional cryptography dependency for review verification.", file=sys.stderr
        )
        return 2
    except (OSError, TypeError, ValueError, RecursionError):
        print(
            "Review unverified. Check the key, validity period, roles and files.", file=sys.stderr
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
