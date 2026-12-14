"""Write SHA256SUMS from the Git index, excluding the manifest itself."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    if Path(os.fsdecode(git("rev-parse", "--show-toplevel").strip())).resolve() != ROOT:
        raise ValueError("Run this script from its own Git repository")
    lines = []
    for row in git("ls-files", "--stage", "-z").split(b"\0"):
        if not row:
            continue
        meta, path = row.split(b"\t", 1)
        mode, oid, stage = meta.split()
        if mode not in {b"100644", b"100755"} or stage != b"0":
            raise ValueError("Unsupported index entry")
        if path == b"SHA256SUMS":
            continue
        key = path.decode("utf8")
        if not key.isprintable() or "\\" in key:
            raise ValueError("Unsupported filename")
        digest = hashlib.sha256(git("cat-file", "blob", oid.decode("ascii"))).hexdigest()
        lines.append(f"{digest}  {key}\n")
    if not lines:
        raise ValueError("Stage files first")
    out = ROOT / "SHA256SUMS"
    if out.is_symlink():
        raise ValueError("Manifest must be a regular file")
    out.write_text("".join(lines), encoding="utf8", newline="\n")
    print(f"Listed {len(lines)} files in SHA256SUMS")


if __name__ == "__main__":
    main()
