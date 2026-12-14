"""Exhaustive small interval tests and offline evidence boundaries for study D."""

from __future__ import annotations

import copy
import itertools
import unittest
from unittest.mock import patch

from progressive import dependencies, schedule
from progressive.estimate import EVIDENCE, read_records
from progressive.prefix import sha
from progressive.stages import file


def optimum(rows, budget):
    """Independently enumerate all consecutive partitions of required rows."""
    result = rows[-1] + 1
    for k in range(min(len(rows), budget)):
        for breaks in itertools.combinations(range(1, len(rows)), k):
            endpoints = (0, *breaks, len(rows))
            result = min(
                result, sum(rows[b - 1] + 1 - rows[a] for a, b in itertools.pairwise(endpoints))
            )
    return result


class GroupingTests(unittest.TestCase):
    def test_optimal_at_every_small_budget(self):
        for bitmap in range(1, 128):
            rows = [x for x in range(7) if bitmap >> x & 1]
            for budget in range(1, 8):
                actual = schedule.group(rows * 2, budget)
                covered = set(x for a, b in actual for x in range(a, b))
                self.assertTrue(set(rows) <= covered)
                self.assertLessEqual(len(actual), budget)
                self.assertEqual(sum(b - a for a, b in actual), optimum(rows, budget))
                extra = schedule.complement(actual, 7)
                self.assertEqual(
                    set(range(7)) - covered, set(x for a, b in extra for x in range(a, b))
                )

    def test_invalid_ranges(self):
        for ids, k in [([], 1), ([-1], 1), ([50304], 1), ([0], 0), ([True], 1), ([1], 1.5)]:
            with self.assertRaises(ValueError):
                schedule.group(ids, k)
        for intervals in [[(0, 2), (1, 3)], [(1, 6)], [(2, 2)], [(3, 1)], [(-1, 1)]]:
            with self.assertRaises(ValueError):
                schedule.complement(intervals, 5)

    def test_unneeded_targets_are_excluded_from_lookup(self):
        probe = dict(start=0, natural=[[1, 2, 3], [4]], routing=[[5, 6]], choices=[7, 8])
        self.assertEqual(schedule.rows(probe), [0, 1, 2, 5, 6])


class RangeTests(unittest.TestCase):
    data = b"abcdefghi"

    def setUp(self):
        self.plan = dict(
            bytes=9,
            header_sha256=sha(b"ab"),
            sha256=sha(self.data),
            ranges=[
                dict(stage=1, start=0, end=2),
                dict(stage=3, start=2, end=3),
                dict(stage=1, start=3, end=7),
                dict(stage=2, start=7, end=9),
            ],
        )

    def read(self, a, b):
        return self.data[a:b]

    def test_boundary_crossing_and_stage_isolation(self):
        with patch.object(schedule, "CHUNK", 4):
            spec = schedule.prepare(self.plan, self.read)
        storage = bytearray(b"?" * 9)
        contacted = []

        def read(a, b):
            contacted.append((a, b))
            return self.read(a, b)

        for i, target in enumerate([b"ab?defg??", b"ab?defghi", self.data], 1):
            contacted.clear()
            calls, size = schedule.receive(spec, i, read, storage)
            expected = [(p["start"], p["end"]) for p in spec["ranges"] if p["stage"] == i]
            self.assertCountEqual(contacted, expected)
            self.assertEqual((calls, size), (len(expected), sum(b - a for a, b in expected)))
            self.assertEqual(storage, target)

    def test_receipt_failures(self):
        spec = schedule.prepare(self.plan, self.read)
        for broken in (lambda a, b: b"", lambda a, b: b"?" * (b - a)):
            with self.assertRaises(ValueError):
                schedule.prepare(self.plan, broken)
            with self.assertRaises(ValueError):
                schedule.receive(spec, 1, broken, bytearray(9))

    def test_transcript_changes_detected(self):
        name = "pythia-14m"
        spec = file(EVIDENCE / "schedules" / (name + ".json"))
        ids = file(EVIDENCE / "pythia-ids.json")
        trial = file(EVIDENCE / "selective" / (name + ".json"))
        case = next(r for r in read_records() if r["model"] == name and r["step"] == schedule.STEP)
        dependencies.receipt(spec, trial, case, ids)
        for i, key, value in [
            (0, "requests", 0),
            (1, "started", 0),
            (2, "cumulative", 1),
            (0, "choices", [2]),
            (1, "nll_sha256", "bad"),
            (0, "negative_controls", []),
            (2, "file_sha256", "bad"),
        ]:
            changed = copy.deepcopy(trial)
            changed["stages"][i][key] = value
            with self.assertRaises(ValueError):
                dependencies.receipt(spec, changed, case, ids)
        for key, value in [("start", 1), ("end", 1), ("stage", 3), ("sha256", "bad")]:
            changed = copy.deepcopy(spec)
            changed["ranges"][1][key] = value
            with self.assertRaises(ValueError):
                schedule.validate(changed, ids)

    def test_direct_load_consistency(self):
        name = "pythia-14m.json"
        trial = file(EVIDENCE / "selective" / name)
        control = file(EVIDENCE / "direct" / name)
        dependencies.direct(control, trial)
        control["selected"][0][0] += 1.0
        with self.assertRaises(ValueError):
            dependencies.direct(control, trial)


if __name__ == "__main__":
    unittest.main()
