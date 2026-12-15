"""阶段二的合成轨迹测试，不读取 BIRD、不请求模型。"""

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from repairlab.analysis import analyze


def trace(qid, y, seed=1, db="a", scores=None, states=None):
    steps = [
        dict(t=i, ok=ok, status=states[i] if states else "nonempty",
             score=scores[i] if scores else 0.5, input_tokens=10, output_tokens=i+1,
             latency_s=0.5)
        for i, ok in enumerate(y)
    ]
    return dict(qid=qid, db_id=db, arm="repair", seed=seed, steps=steps)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "stage2"

    def read_csv(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_prefix_first_hit_and_breakage(self):
        paths = [
            trace("q1", [0, 1, 0], scores=[1, 0.6, 0.6],
                  states=["syntax", "empty", "nonempty"]),
            trace("q2", [1, 0, 1], scores=[0.3, 0.8, 1]),
            trace("q3", [0, 0, 0], states=["schema", "timeout", "invalid"]),
        ]
        summary = analyze(paths, self.out)
        rows = summary["rounds"]
        self.assertEqual([r["ever"] for r in rows], [1/3, 2/3, 2/3])
        self.assertEqual([r["current"] for r in rows], [1/3, 1/3, 1/3])
        self.assertEqual([r["selected"] for r in rows], [1/3, 1/3, 2/3])
        self.assertEqual([r["first_hit_n"] for r in rows], [1, 1, 0])
        self.assertEqual([r["at_risk_n"] for r in rows], [3, 2, 1])
        self.assertIsNone(rows[0]["fixed_rate"])
        self.assertEqual(rows[1]["fixed_rate"], 0.5)
        self.assertEqual(rows[2]["broken_rate"], 1)
        self.assertEqual(rows[2]["first_hit_given_at_risk"], 0)
        self.assertEqual(rows[2]["mean_tokens"], 36)
        self.assertEqual(rows[2]["mean_latency_s"], 1.5)
        self.assertFalse(summary["cv"])
        self.assertIn("3/3", (self.out / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(len(self.read_csv("rounds.csv")), 3)
        plot = ET.parse(self.out / "curves.svg")
        self.assertEqual(len(plot.findall(".//{*}polyline")), 3)
        json.dumps(summary, allow_nan=False)

    def test_question_weighting_and_full_path_exclusion(self):
        paths = [
            trace("q1", [0, 1]), trace("q1", [0, 1], seed=2),
            trace("q2", [0, 0]), trace("q2", [1, None], seed=2), trace("q3", []),
        ]
        info = analyze(paths, self.out)
        self.assertEqual((info["n_valid"], info["n_traces"]), (3, 5))
        self.assertEqual((info["n_valid_questions"], info["n_questions"]), (2, 3))
        self.assertEqual(info["n_partial_questions"], 1)
        row = info["rounds"][1]
        self.assertEqual((row["fixed_n"], row["prev_wrong_n"]), (2, 3))
        self.assertEqual(row["fixed_rate"], 0.5)
        self.assertIsNone(row["broken_rate"])
        self.assertEqual(row["current"], 0.5)
        self.assertEqual(row["selected"], 0)
        transitions = self.read_csv("transitions.csv")
        self.assertEqual({r["state"] for r in transitions}, {"status", "ok", "joint"})
        for t in ("all", "1"):
            tr = next(r for r in transitions if r["state"] == "ok" and r["to_t"] == t
                      and r["source"] == "wrong" and r["target"] == "right")
            self.assertEqual((tr["count"], tr["source_count"]), ("2", "3"))
            self.assertEqual(float(tr["probability"]), 0.5)

    def test_cv_excludes_entire_database(self):
        paths = [trace("q1", [0, 1], db="a"), trace("q1", [0, 1], seed=2, db="a"),
                 trace("q2", [0, 1], db="a"), trace("q3", [0, 0], db="b")]
        info = analyze(paths, self.out)
        self.assertEqual(len(info["cv"]), 8)
        for row in info["cv"]:
            # 在 a 库上仅由 b 库估计的 p=0.25，在 b 库上仅由 a 库估计的 p=5/6。
            self.assertAlmostEqual(row["log_loss"], (2*math.log(4)+math.log(6))/3)
            self.assertAlmostEqual(row["brier"], (2*(3/4)**2+(5/6)**2)/3)
            self.assertEqual(row["n"], 4)
            self.assertEqual(row["weight"], 3)
        self.assertEqual(len(self.read_csv("markov_cv.csv")), 24)

    def test_history_effect_controlled_for_round(self):
        paths = [
            trace(f"{db}x", [0, 0, 1, 0], db=db,
                  states=["schema", "nonempty", "nonempty", "nonempty"])
            for db in ("a", "b")
        ] + [
            trace(f"{db}y", [0, 0, 0, 0], db=db)
            for db in ("a", "b")
        ]
        info = analyze(paths, self.out)
        brier = {r["model"]: r["brier"] for r in info["cv"] if r["feature"] == "status"}
        # t=2 时上一稿相同，更早一稿的状态区分了两个样本。
        # t=3 时上两稿都相同，加入轮次可避免合并不同轮次。
        self.assertAlmostEqual(brier["by_round"], (0.25**2 + 0.5**2 + (1/6)**2) / 3)
        self.assertAlmostEqual(brier["second_by_round"], (2*0.25**2 + (1/6)**2) / 3)
        self.assertLess(brier["second_by_round"], brier["by_round"])
        self.assertIn("second_by_round", (self.out / "report.md").read_text(encoding="utf-8"))

    def test_missing_labels_and_missing_usage(self):
        a = trace("q1", [1, 1])
        a["steps"][1]["input_tokens"] = None
        rows = analyze([a], self.out)["rounds"]
        self.assertEqual(rows[0]["mean_tokens"], 11)
        self.assertIsNone(rows[1]["mean_tokens"])
        self.assertIsNone(rows[1]["first_hit_given_at_risk"])
        self.assertEqual(rows[1]["mean_output_tokens"], 3)
        for paths in ([trace("q1", [1, None])], []):
            info = analyze(paths, self.out)
            self.assertEqual(info["n_valid"], 0)
            self.assertFalse(info["rounds"])
            self.assertFalse(self.read_csv("transitions.csv"))
            self.assertFalse(ET.parse(self.out / "curves.svg").findall(".//{*}polyline"))

    def test_mismatched_input_rejected(self):
        a = trace("q1", [1])
        for b in (a, trace("q2", [1, 0]), dict(trace("q2", [1]), arm="resample"),
                  trace("q2", [1], states=["timeout"]), trace("q2", [1], scores=[float("nan")])):
            with self.assertRaises(ValueError):
                analyze([a, b], self.out)

    def test_split_and_database_isolation(self):
        a = trace("train:1", [0, 1])
        with self.assertRaises(ValueError):
            analyze([a, trace("dev:2", [0, 1])], self.out)
        with self.assertRaises(ValueError):
            analyze([a, trace("train:1", [0, 1], db="b", seed=2)], self.out)


if __name__ == "__main__":
    unittest.main()
