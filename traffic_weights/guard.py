"""Local, read-only download checks for a folder or a file you control.

No network access. No URL collection. The optional stream operation writes
unchanged bytes only to an explicitly named new file. Nothing is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .artifacts import (
    CATALOG_LIMIT,
    FORMAT,
    Catalog,
    inspect_file,
    inspect_stream,
    regular,
    snapshot,
)


def emit(event):
    print(json.dumps(event, ensure_ascii=True, separators=(",", ":")), flush=True)


def private_output(path):
    """Create a new output with owner-only permissions on POSIX."""
    return open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))


class Watch:
    """Poll a single local folder. Ignore unchanged files already there at startup."""

    def __init__(self, folder, catalog, *, names=False):
        self.folder = Path(folder)
        info = self.folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
        ):
            raise ValueError("Select a real local directory")
        self.root = (info.st_dev, info.st_ino)
        self.catalog = catalog
        self.names = names
        self.known = self.inventory()
        self.pending = set()
        self.ids = {}
        self.counter = 0
        self.last = {}

    def inventory(self):
        info = self.folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.root:
            raise ValueError("Folder replaced during watch")
        current = {}
        with os.scandir(self.folder) as entries:
            for e in entries:
                try:
                    info = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if regular(info) and info.st_nlink == 1:
                    current[e.name] = snapshot(info)
        return current

    def poll(self):
        current = self.inventory()
        events = []
        for name, state in list(self.last.items()):
            if state[0] == "byte_match" and self.known.get(name) != current.get(name):
                item = dict(item=self.ids[name], status="previous_match_invalidated")
                if self.names:
                    item["name"] = name
                events.append(item)
                self.last.pop(name, None)
        for name in self.known.keys() - current.keys():
            self.pending.discard(name)
            self.ids.pop(name, None)
            self.last.pop(name, None)
        for name, stamp in current.items():
            changed = self.known.get(name) != stamp
            if not changed and name not in self.pending:
                continue
            if self.known.get(name, ())[:2] != stamp[:2]:
                self.ids.pop(name, None)
                self.last.pop(name, None)
            try:
                report = inspect_file(self.folder / name, self.catalog, prefix_only=changed)
            except (OSError, ValueError):
                # Still being renamed or written, or no longer a regular file.
                self.pending.add(name)
                continue
            if report["status"] in {"prefix_match", "changed_during_check"}:
                self.pending.add(name)
            else:
                self.pending.discard(name)
            if "format" not in report:
                continue
            if name not in self.ids:
                self.counter += 1
                self.ids[name] = self.counter
            # Print transitions only. Never include a path or name by default.
            state = (
                report["status"],
                tuple(report.get("candidates", [])),
                tuple(report.get("matches", [])),
                report["format"],
            )
            if self.last.get(name) == state:
                continue
            self.last[name] = state
            event = dict(item=self.ids[name], **report)
            if self.names:
                event["name"] = name
            events.append(event)
        self.known = current
        return events


def load_catalog(args):
    if args.catalog is None:
        if args.catalog_sha256:
            raise ValueError("A custom catalog is needed for a catalog digest")
        return Catalog.bundled()
    with args.catalog.open("rb") as handle:
        return Catalog.from_bytes(handle.read(CATALOG_LIMIT + 1), args.catalog_sha256)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, help="Use a local trust list instead of the bundled one"
    )
    parser.add_argument(
        "--catalog-sha256", help="Require this independently obtained catalog digest"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="Inspect one regular file without loading the model")
    check.add_argument("path", type=Path)
    stream = sub.add_parser("stream", help="Inspect a binary download provided on standard input")
    stream.add_argument(
        "--save-new", type=Path, help="Also save all incoming bytes. Never overwrites."
    )
    for command in (check, stream):
        command.add_argument(
            "--require-match",
            action="store_true",
            help="Return exit code 3 unless an entire file matches",
        )
    watch = sub.add_parser(
        "watch", help="Only newly created or changing regular files in one folder"
    )
    watch.add_argument("path", type=Path)
    watch.add_argument("--names", action="store_true", help="Also show local base names")
    watch.add_argument("--interval", type=float, default=1, help="Seconds per poll (0.2 to 60)")
    watch.add_argument("--seconds", type=float, help="Stop after this many seconds")
    enroll = sub.add_parser(
        "register", help="Create a new catalog from explicitly trusted local files"
    )
    enroll.add_argument("out", type=Path)
    enroll.add_argument("files", nargs="+", type=Path)
    return parser


def main(argv=None):
    args = cli().parse_args(argv)
    try:
        if args.action == "register":
            # Neutral labels avoid accidentally publishing private filenames.
            entries = [
                inspect_file(p, Catalog(), enroll=f"local-{i}") for i, p in enumerate(args.files, 1)
            ]
            body = (
                json.dumps(
                    dict(format=FORMAT, entries=[asdict(p) for p in entries]),
                    indent=2,
                    ensure_ascii=True,
                )
                + "\n"
            ).encode()
            Catalog.from_bytes(body)
            with private_output(args.out) as dest:
                dest.write(body)
            emit(dict(registered=len(entries), catalog_sha256=hashlib.sha256(body).hexdigest()))
            return 0
        registry = load_catalog(args)
        if args.action == "watch":
            if not 0.2 <= args.interval <= 60 or (
                args.seconds is not None and not 0 < args.seconds < 1e9
            ):
                raise ValueError("Check the polling interval and duration")
            monitor = Watch(args.path, registry, names=args.names)
            begin = time.monotonic()
            emit(dict(status="watching", recursive=False, names=args.names))
            while args.seconds is None or time.monotonic() - begin < args.seconds:
                for event in monitor.poll():
                    emit(event)
                time.sleep(args.interval)
            return 0
        if args.action == "check":
            result = inspect_file(args.path, registry)
        elif args.save_new is None:
            result = inspect_stream(sys.stdin.buffer, registry, notify=emit)
        else:
            # Failure or interruption can leave an incomplete file. Never execute it.
            with private_output(args.save_new) as dest:
                result = inspect_stream(sys.stdin.buffer, registry, notify=emit, destination=dest)
        emit(result)
        return 3 if args.require_match and result["status"] != "byte_match" else 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RecursionError) as exc:
        # Do not echo local paths, file contents or private names on failure.
        print(
            f"Inspection failed ({type(exc).__name__}). Check inputs, access and destination.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
