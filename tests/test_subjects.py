"""Check the free-text experiment, especially masking and generation boundaries."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import subjects as s
from byte_model import ByteLM
from traffic import SUBJECT_PATH, compact, request


class LanguageStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s.settings()

    def test_reply_validation(self):
        rows = [dict(rid="r01", text="Where is it?")]
        c = s.SubjectCompiler(rows)

        def lower(reply):
            return c.lower("POST", SUBJECT_PATH, 200, "application/json", request(rows[0]), reply)

        for bad in [
            b"{}",
            b'{"id":"r01","subject":"a","subject":"b"}',
            b'{"id":"r02","subject":"a"}',
            b'{"id":"r01","queue":"A"}',
            compact(dict(id="r01", subject="a" * 1050)),
            compact(dict(id="r01", subject="\x03")),
        ]:
            with self.assertRaises(ValueError):
                lower(bad)
        valid = compact(dict(id="r01", subject="b" * 31 + "π"))
        event = lower(valid)
        self.assertEqual(event.response_prefix, b"b" * 31 + b"\xcf")
        self.assertEqual(event.sequence, 0)
        with self.assertRaises(ValueError):
            lower(valid)

    def test_subject_https(self):
        rows = s.training_rows()[:7]
        answers = {r["rid"]: "Shipment " + str(i) for i, r in enumerate(rows)}
        tls = []
        memory = []
        a = s.replay(rows, answers, tls.append)
        b = s.replay(rows, answers, memory.append, https=False)
        self.assertEqual(tls, memory)
        self.assertEqual(a, b)
        self.assertEqual([v.sequence for v in tls], list(range(7)))
        self.assertEqual(tls[2].response_prefix, b"Shipment 2")

    def test_response_control(self):
        for text in ["Alpha", "Subject line", "🍇", "An issue"]:
            changed = s.change_one_byte(text)
            self.assertEqual(len(changed.encode()), len(text.encode()))
            self.assertEqual(
                sum(a != b for a, b in zip(text.encode(), changed.encode(), strict=True)), 1
            )
        with self.assertRaises(ValueError):
            s.change_one_byte("")

    def test_byte_target_boundary(self):
        cases = [("Who?", b"AB"), ("a" * 94, b"x" * 32), ("a", b"")]
        x, y, i, n = s.pack(cases)
        self.assertEqual(tuple(x.shape), (3, 128))
        self.assertEqual(i.tolist(), [5, 95, 2])
        self.assertEqual(n.tolist(), [2, 32, 0])
        self.assertEqual(y[s.byte_mask(i, n)].tolist(), list(b"AB" + b"x" * 32))
        self.assertEqual(int(s.byte_mask(i, n, True).sum()), 37)
        self.assertEqual(y[torch.arange(3), i + n].tolist(), [s.STOP] * 3)
        self.assertEqual(x[torch.arange(3), i].tolist(), [10] * 3)
        for bad in [("a" * 95, b""), ("a", b"x" * 33), ("b\n", b""), ("", b"a")]:
            with self.assertRaises(ValueError):
                s.pack([bad])

    def test_generation_receives_no_answers(self):
        rows = ["Door locked", "Of what", "π"]
        net = ByteLM(701).eval()
        with torch.inference_mode():
            got = s.free_run(net, rows)
            expected = []
            for r in rows:
                prefix = [2, *r.encode(), 10]
                pred = []
                for _ in range(s.GENERATE):
                    k = int(net(torch.tensor([prefix + pred]))[0, -1].argmax())
                    if k == s.STOP:
                        break
                    pred.append(k)
                expected.append(bytes(pred))
        self.assertEqual(got, expected)
        a = s.fixed_context(net, [(q, b"ABC") for q in rows])
        b = s.fixed_context(net, [(q, b"WXY") for q in rows])
        np.testing.assert_array_equal(a[0][::3], b[0][::3])
        self.assertEqual(a[2].tolist(), list(b"ABC" * 3))

    def test_ngram_and_prefix(self):
        train = [("a", b"xxaa"), ("b", b"xxab")]
        pred, info, free = s.char_model(train, [("abc", b"abc"), ("abc2", b"abc2")])
        self.assertEqual(len(pred), 7)
        self.assertTrue(np.isfinite(info).all())
        self.assertEqual(free[0], free[1])
        self.assertEqual(s.equal_prefix(b"foo", b"food"), 3)
        self.assertEqual(s.equal_prefix(b"abc", b"aac"), 1)
        self.assertEqual(s.free_stats([b"abc"], [b"ab"])["exact"], 0)

    @unittest.skipUnless(
        (ROOT / "results/subject-evaluation.json").exists(), "optional generation study"
    )
    def test_measured_rollouts(self):
        records = json.loads((ROOT / "results/subject-rollouts.json").read_text())
        info = json.loads((ROOT / "results/subject-evaluation.json").read_text())
        obs = json.loads((ROOT / "results/subject-observed.json").read_text())
        self.assertEqual(obs["base"]["exact"], [192])
        self.assertEqual(obs["changed"]["exact"], [])
        self.assertEqual(obs["base"]["sha256"][0], obs["changed"]["sha256"][0])
        self.assertNotEqual(obs["base"]["sha256"][1], obs["changed"]["sha256"][1])
        with np.load(ROOT / "results/subject-predictions.npz", allow_pickle=False) as a:
            truth = a["target"]
            self.assertEqual(len(truth), info["n_bytes"])
            self.assertEqual(int(a["lengths"].sum()), len(truth))
            for k, v in info["results"].items():
                if k != "nearest":
                    self.assertEqual(int((a[k + "_pred"] == truth).sum()), v["matching_bytes"])
                    self.assertAlmostEqual(float(a[k + "_bits"].mean()), v["bpb"])
                for target in ["service", "release"]:
                    output = [bytes.fromhex(t) for t in records["prefix_hex"][k]]
                    ref = [bytes.fromhex(t) for t in records["prefix_hex"][target]]
                    self.assertEqual(s.free_stats(output, ref), v["to_" + target])
        source = s.service(ROOT / "data")
        self.assertEqual(
            [source[k].encode()[:12].hex() for k in records["rid"]],
            records["prefix_hex"]["service"],
        )
