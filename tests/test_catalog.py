"""Counterexamples, paired inference, measured retrieval and local probes."""

import hashlib
import itertools
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "browser")]
RES = ROOT / "results"

from stream_data import stream_data

import catalog
import demo
import monitor
from evaluate import npz
from fit import POLICIES, digest, inputs


def read(k):
    return json.loads((RES / (k + ".json")).read_text())


class Paired(unittest.TestCase):
    def test_any_three_symbols_force_a_rule(self):
        for k, indices in zip(POLICIES, catalog.MAPS, strict=True):
            for seen in itertools.permutations(range(4), 3):
                family = catalog.Consistency()
                for i, count in zip(seen, (6, 2, 1), strict=True):
                    family.observe(i, indices[i])
                    self.assertEqual(len(family.remaining), count)
                self.assertEqual(family.remaining, [k])
                family.observe(seen[0], (indices[seen[0]] + 1) % 4)
                self.assertEqual(family.first_empty, 4)
                self.assertFalse(family.remaining)

    def test_budget_monotone(self):
        evidence = catalog.Consistency(1)
        for i in range(3):
            for _ in range(2):
                evidence.observe(i, i)
        self.assertEqual(evidence.remaining, ["ABCD"])
        evidence.observe(0, 1)
        self.assertEqual(evidence.remaining, ["ABCD"])
        evidence.observe(1, 0)
        self.assertEqual(evidence.remaining, [])
        for v in (-1, 0.1, True):
            with self.assertRaises(ValueError):
                catalog.Consistency(v)
        for v in (5, -1, 1.5, True):
            with self.assertRaises(ValueError):
                evidence.observe(2, v)

    def test_transient_unique(self):
        r = catalog.run(kind="prompt", https=False)
        self.assertEqual(r["extra_paired_check"]["first_unique"], 3)
        self.assertEqual(r["extra_paired_check"]["first_empty"], 6)
        self.assertEqual(r["with_paired_check"], "abstain")
        self.assertNotIn("paired_original_shared", r["held_out_matches"])
        self.assertEqual(r["held_out_matches"]["fitted"], 165)
        self.assertNotIn("theta_mean", r["closest_in_forced_catalog"])
        r = catalog.run(kind="shuffled", https=False)
        self.assertEqual(r["with_paired_check"], "abstain")
        self.assertNotIn("held_out_matches", r)

    def test_early_ambiguity(self):
        first = catalog.run(kind="BCDA", n=1, https=False)
        self.assertEqual(first["with_paired_check"], "abstain")
        self.assertEqual(len(first["extra_paired_check"]["compatible"]), 6)
        self.assertNotIn("theta_ordered", first["closest_in_forced_catalog"])
        third = catalog.run(kind="BCDA", n=3, https=False)
        self.assertEqual(third["with_paired_check"], "BCDA")
        self.assertEqual(third["held_out_matches"]["paired_original_shared"], 180)
        self.assertEqual(third["held_out_matches"]["paired_original_qwen"], 150)

    def test_rotation_replay_and_switch(self):
        r = catalog.run(kind="BCDA", https=True)
        self.assertEqual(r["with_paired_check"], "BCDA")
        self.assertEqual(r["held_out_matches"]["fitted"], 182)
        self.assertEqual(r["closest_in_forced_catalog"]["weights"]["best"], "BCDA")
        self.assertFalse(r["exact_original_local_head"])
        self.assertEqual(catalog.run(kind="ABCD", https=False)["exact_original_local_head"], True)
        r = catalog.run(kind="switch", https=False)
        self.assertEqual(r["extra_paired_check"]["first_empty"], 257)

    def test_all_paired_trials(self):
        rec = read("paired-catalog")
        for k, v in rec["summary"].items():
            self.assertEqual(len(v["trials"]), 256)
            expect = 0 if k == "BCDA" else 256
            self.assertEqual(v["rejected"], expect)
            for r in v["trials"]:
                self.assertEqual(sorted(r["survivors"], reverse=True), r["survivors"])
                if k == "switch":
                    self.assertEqual(r["first_empty"], 257)
        self.assertEqual(rec["summary"]["prompt"]["ever_unique"], 120)

    def test_routing_workflows(self):
        for k, n in [("shared", 182), ("qwen", 156), ("independent", 142)]:
            for stream in ("base", "rotate"):
                out = demo.run(basis=k, stream=stream)
                self.assertEqual(out["matches_selected_stream"], n)
                self.assertIn("local_head_sha256", out)
        f = monitor.run(https=False)
        self.assertEqual(f["by_class_mixture"]["first_cross"], 308)
        self.assertEqual(f["by_class_mixture"]["replies_to_alarm"], 52)
        self.assertIsNone(f["aggregate"]["first_cross"])
        self.assertIsNone(
            monitor.run(change="fixed", https=False)["by_class_mixture"]["first_cross"]
        )
        with self.assertRaises(ValueError):
            monitor.run(at=0, https=False)


class StoredEvidence(unittest.TestCase):
    def test_text_digests_and_decodes(self):
        z = npz(RES / "text-theta.npz")
        for k, tokens in [("qwen", 16), ("mini", 8)]:
            self.assertEqual(z[k + "_ABCD"].shape, (tokens, 128))
            self.assertGreater(read("text-space")[k]["rotated_mean"], 0.98)
            self.assertEqual(read("text-space")[k]["rotated_matches"], 0)
            self.assertLess(read("text-space")[k]["decoded_matches"], 192)
        self.assertNotEqual(
            read("text-theta")["qwen_ABCD"]["sha256"], read("text-theta")["mini_ABCD"]["sha256"]
        )

    def test_browser_storage_precise(self):
        import base64

        s = stream_data()
        data = base64.b64decode(s["bf16"])
        self.assertEqual(len(data), 704 * 2048 * 2)
        self.assertEqual(hashlib.sha256(data).hexdigest(), s["sha256"])
        words = np.frombuffer(data, dtype="<u2").astype("<u4")
        h = (words << 16).view("<f4").reshape(704, 2048)
        rows, x, y, sp = inputs()
        self.assertEqual(len(s["requests"]), 512)
        np.testing.assert_array_equal(h[512:], npz(ROOT / "data/features.npz")["h"][sp["test"]])
        scores = read("browser-stream")
        heads = npz(RES / "heads.npz")
        self.assertEqual(len(scores), 28)
        for name, row in scores.items():
            self.assertEqual(row["local_sha256"], digest(heads[name]))
            self.assertTrue(row["matches_python"])
            self.assertEqual(row["same_decisions"], 192)

    def test_release_live_probe(self):
        from byte_model import from_file, settings
        from watch import probe_at_match

        settings()
        net = from_file(RES / "byte-target.safetensors")
        result = probe_at_match(net, "Where is my order")
        self.assertEqual(result["next_byte_candidates"][0]["byte"], 101)
        self.assertAlmostEqual(result["next_byte_candidates"][0]["probability"], 0.184279, 5)
        self.assertEqual(result["constrained_letter_if_ticket_ends_here"], "D")
        with self.assertRaises(ValueError):
            probe_at_match(net, "a" * 95)

    @unittest.skipUnless((RES / "space.json").is_file(), "full Theta run")
    def test_library_from_saved_latents(self):
        from space import METHODS

        z = npz(RES / "latents.npz")
        heads = npz(RES / "heads.npz")
        meta = read("theta")
        self.assertTrue(meta["complete"])
        self.assertEqual(meta["unique"], 215)
        self.assertEqual(set(z), set(heads))
        self.assertEqual(len(z), meta["checkpoints"])
        ds = read("digests")
        seen = {}
        for k, v in z.items():
            self.assertEqual(v.shape, (32, 128))
            self.assertTrue(np.isfinite(v).all())
            if ds[k] in seen:
                np.testing.assert_array_equal(v, seen[ds[k]])
            else:
                seen[ds[k]] = v
        study = read("space")
        for tag in ["native", "ref"]:
            lib = study["library"][tag]
            for name in METHODS:
                m = lib[name]
                a = np.asarray(m["similarities"])
                self.assertTrue(np.isfinite(a).all())
                self.assertEqual(a.shape, (24, 24))
                self.assertEqual(int((np.argmax(a, axis=1) == np.arange(24)).sum()), m["correct"])
            self.assertEqual(lib["raw"]["correct"], 24)
            self.assertEqual(lib["profile"]["correct"], 24)
        self.assertEqual(study["library"]["ref"]["mean"]["correct"], 1)
        self.assertEqual(study["library"]["ref"]["ordered"]["correct"], 24)
        for k in ("ABCD", "BCDA", "DACB"):
            q = catalog.run(kind=k, https=False)
            for key, method in [
                ("theta_mean", "mean"),
                ("theta_ordered", "ordered"),
                ("weights", "raw"),
                ("centered_scores", "profile"),
            ]:
                v = study["library"]["ref"][method]["best"][POLICIES.index(k)]
                self.assertEqual(q["closest_in_forced_catalog"][key]["best"], v)

    @unittest.skipUnless((RES / "refine.json").is_file(), "optional refinement")
    def test_refinement_reconstruction(self):
        from byte_model import fingerprint, from_file

        target = read("byte-release")["sha256"]
        tr = read("refine-trace")
        self.assertEqual(tr["steps"], 10)
        self.assertEqual(len(tr["trace"]), tr["steps"])
        self.assertEqual(tr["target"], target)
        self.assertNotEqual(tr["sha256"], target)
        self.assertEqual(
            tr["sha256"], fingerprint(from_file(RES / "byte-refined.safetensors").state_dict())
        )
        raw = npz(RES / "byte-decisions.npz")
        got = npz(RES / "refine-decisions.npz")
        for c in ("initial", "refined"):
            for tail, name in [("byte", "matching_bytes"), ("letter", "matching_letters")]:
                self.assertEqual(
                    int((got[c + "_" + tail] == raw["base_128_" + tail]).sum()),
                    read("refine")[c][name],
                )
        self.assertEqual(int(npz(RES / "byte-refined-code.npz")["valid"].sum()), 1548)
