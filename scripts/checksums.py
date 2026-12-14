"""Check a release's listed files using Python 3.11+ and the standard library."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = ROOT / "SHA256SUMS"
    files = set()
    errors = []
    for row in manifest.read_text(encoding="utf-8").splitlines():
        item = re.fullmatch(r"([0-9a-f]{64})  (.+)", row)
        if not item:
            raise ValueError("Malformed checksum record")
        sha, relative = item.groups()
        path = ROOT / relative
        if (
            not path.resolve().is_relative_to(ROOT)
            or path.resolve() != path
            or Path(relative).is_absolute()
            or path == manifest
            or path in files
            or "/".join(Path(relative).parts) != relative
        ):
            raise ValueError("Unexpected manifest path " + relative)
        files.add(path)
        if not path.is_file():
            errors.append(f"Missing file {relative}")
            continue
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                errors.append(f"Changed file {relative}")
    if not files or errors:
        raise SystemExit("\n".join(errors) or "Empty manifest")
    print(f"PASS  {len(files)} listed files match SHA256SUMS")


if __name__ == "__main__":
    verify()
