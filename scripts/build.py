"""Build an executable Python ZIP containing just the general receiver.

Requires only Python to build. The executing Python still needs NumPy.
Optional compiler and Theta dependencies are intentionally external.
"""

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(destination):
    files = {"__main__.py": b"from traffic_weights.cli import main\nraise SystemExit(main())\n"}
    package = ROOT / "traffic_weights"
    for p in [
        *sorted(package.glob("*.py")),
        *sorted(package.glob("theta-*.json")),
        ROOT / "LICENSE",
        ROOT / "licenses" / "WeightSpace-Labs-MIT.txt",
    ]:
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w") as z:
        for key, data in files.items():
            entry = zipfile.ZipInfo(key, (2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    print(hashlib.sha256(destination.read_bytes()).hexdigest(), destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "dist" / "traffic-weights.pyz")
    build(p.parse_args().output)
