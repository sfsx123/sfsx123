"""Synthetic-only checks for replay, isolation, weighting and score calibration."""
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

from repairlab import policy


def trace(qid, db_id, labels, seed=0, arm="repair"):
    steps = [dict(t=t, status="nonempty", score=0.5, fingerprint=f"result-{t}",
                  nrows=4, ncols=1, sql=f"SELECT {t}", input_tokens=90,
                  output_tokens=10, latency_s=0.125, ok=ok)
             for t, ok in enumerate(labels)]
    return dict(qid=qid, db_id=db_id, arm=arm, seed=seed, steps=steps)


def metric(summary, name):
    return next(m for m in summary["metrics"] if m["policy"] == name)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.train = [trace(f"train:{i}", f"fit{i}", values)
                      for i, values in enumerate(((1, 0, 1), (0, 1, 0), (1, 1, 0), (0, 1, 1)))]
        self.dev = [trace("dev:0", "a", [0, 1, 0]), trace("dev:1", "b", [1, 0, 0])]

    def test_frozen_model_database_holdout_and_output(self):
        model = policy.fit(self.train, self.out, cost_per_1k=0.05)
        self.assertEqual(json.loads((self.out / "policy_model.json").read_text(encoding="utf-8")),
                         model)
        self.assertFalse(set(model["train_dbs"]) & set(model["calibration_dbs"]))
        self.assertTrue(model["calibration_applied"])
        changed = deepcopy(self.train)
        for tr in changed:
            if tr["db_id"] in model["calibration_dbs"]:
                for s in tr["steps"]:
                    s["ok"] = 1-s["ok"]
        re_fit = policy.fit(changed, self.out, cost_per_1k=0.05)
        for key in ("rank", "current", "history", "p01", "p10"):
            self.assertEqual(model[key], re_fit[key])
        self.assertNotEqual(model["offset"], re_fit["offset"])
        snapshot = deepcopy(model)
        results = policy.evaluate(self.dev, model, self.out)
        self.assertEqual(snapshot, model)
        self.assertEqual(results["cost_per_1k"], 0.05)
        self.assertEqual(results, json.loads((self.out / "policy_summary.json").read_text(encoding="utf-8")))
        self.assertTrue((self.out / "policy_report.md").exists())
        for m in results["metrics"]:
            self.assertAlmostEqual(m["ex"]+m["never"]+m["missed"]+m["lost"], 1)
            self.assertAlmostEqual(m["utility"], m["ex"] - 0.05*m["tokens"]/1000)
            self.assertLessEqual(m["delta_ex_lo"], m["delta_ex_hi"])
        self.assertEqual(metric(results, "fixed_2/latest")["delta_ex_hi"], 0)
        for d in results["contrasts"]:
            a, b = metric(results, d["treatment"]), metric(results, d["control"])
            for k in ("ex", "tokens", "utility"):
                self.assertAlmostEqual(d[f"delta_{k}"], a[k] - b[k])
        for name in ("policy_decisions.csv", "policy_by_db.csv", "policy_metrics.csv",
                     "policy_contrasts.csv"):
            with (self.out / name).open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            if name == "policy_decisions.csv":
                for row in rows:
                    self.assertTrue(0 <= int(row["chosen"]) <= int(row["stop"]) <= 2)

    def test_prefix_and_label_information_barrier(self):
        def observed_only():
            yield {k: v for k, v in self.dev[0]["steps"][0].items() if k != "ok"}
            self.fail("The decision rule consumed a future candidate")

        self.assertEqual(policy.decide(observed_only(), "first_exec", "latest"), (0, 0))
        model = policy.fit(self.train, self.out)
        steps = self.dev[0]["steps"]
        masked = [{k: v for k, v in s.items() if k != "ok"} for s in steps]
        for rule, selector in policy._policies(2, True):
            self.assertEqual(policy.decide(steps, rule, selector, model),
                             policy.decide(masked, rule, selector, model))

    def test_reject_split_arm_horizon_and_db_leakage(self):
        model = policy.fit(self.train, self.out)
        with self.assertRaises(ValueError):
            policy.fit(self.dev, self.out)
        with self.assertRaises(ValueError):
            policy.fit([self.train[0], self.train[0]], self.out)
        for case in (self.train, [trace("dev:1", model["calibration_dbs"][0], [0, 0, 0])],
                     [trace("spider:2", "x", [0, 1])],
                     [trace("dev:2", "z", [0, 1, 0], arm="resample")]):
            with self.assertRaises(ValueError):
                policy.evaluate(case, model, self.out)

    def test_unknown_labels_coverage_and_equal_question_weight(self):
        rows = [trace("spider:0", "x", [1], seed=0), trace("spider:0", "x", [1], seed=1),
                trace("spider:1", "x", [0]), trace("spider:2", "y", [None])]
        summary = policy.evaluate(rows, None, self.out)
        self.assertEqual(summary["coverage"]["dropped_traces"], 1)
        direct = metric(summary, "fixed_0/latest")
        self.assertEqual(direct["ex"], 0.5)
        self.assertEqual(direct["never"], 0.5)
        self.assertIsNone(direct["delta_ex_lo"])
        with self.assertRaises(ValueError):
            policy.evaluate([rows[-1]], None, self.out)

    def test_loss_types_and_costs(self):
        rows = [trace("dev:0", "x", [0, 0, 0]), trace("dev:1", "x", [0, 0, 1]),
                trace("dev:2", "x", [1, 0, 0]), trace("dev:3", "x", [1, 1, 1])]
        summary = policy.evaluate(rows, None, self.out)
        middle = metric(summary, "fixed_1/latest")
        for key in ("ex", "never", "missed", "lost"):
            self.assertEqual(middle[key], 0.25)
        self.assertEqual(middle["tokens"], 200)
        self.assertEqual(middle["calls"], 2)
        self.assertEqual(middle["latency_s"], 0.25)
        self.assertEqual(metric(summary, "fixed_1/score")["lost"], 0)

    def test_empty_results_are_valid_but_errors_are_not_votes(self):
        steps = self.dev[0]["steps"]
        steps[0].update(status="schema", fingerprint=None)
        steps[1].update(status="empty", fingerprint="empty")
        steps[2].update(status="empty", fingerprint="empty")
        self.assertEqual(policy.decide(steps, "first_exec", "latest"), (1, 1))
        self.assertEqual(policy.decide(steps, "repeat", "vote"), (2, 1))
        steps[1].update(status="schema", fingerprint=None)
        self.assertEqual(policy.decide(steps, "repeat", "vote"), (2, 2))

    def test_one_class_one_db_and_no_executable_training_queries(self):
        rows = [trace("train:0", "a", [1, 1, 1])]
        model = policy.fit(rows, self.out)
        self.assertFalse(model["calibration_applied"])
        self.assertTrue(all(math.isfinite(x) for x in model["rank"]))
        for s in rows[0]["steps"]:
            s.update(status="invalid", ok=0, fingerprint=None)
        model = policy.fit(rows, self.out)
        self.assertEqual(model["n_rank"], 0)
        self.assertTrue(policy.evaluate([self.dev[1]], model, self.out)["fitted"])

    def test_markov_decision_changes_with_cost(self):
        model = policy.fit(self.train, self.out)
        model.update(p01=0.9, p10=0.1, cost_per_1k=0, rank=[0.]*11, offset=0.)
        steps = self.dev[0]["steps"]
        self.assertEqual(policy.decide(steps, "markov", "latest", model), (2, 2))
        model["cost_per_1k"] = 10
        self.assertEqual(policy.decide(steps, "markov", "latest", model), (0, 0))

    def test_history_feature_can_change_stopping_rule(self):
        model = policy.fit(self.train, self.out)
        model["current"] = [1.] + [0.] * (len(model["current"])-1)
        # Only the history model can react to a repeated execution fingerprint.
        model["history"] = model["current"] + [0., 0., 0., -2., 0., 0., 0.]
        steps = self.dev[0]["steps"]
        steps[1]["fingerprint"] = steps[0]["fingerprint"]
        self.assertEqual(policy.decide(steps, "gain_current", "latest", model), (2, 2))
        self.assertEqual(policy.decide(steps, "gain_history", "latest", model), (1, 1))

    def test_confidence_rules_keep_a_common_heuristic_benchmark(self):
        model = policy.fit(self.train, self.out)
        model.update(rank=[0.] * 11, offset=-5.)
        self.dev[0]["steps"][0]["score"] = 0.95
        raw = policy.evaluate(self.dev, None, self.out)
        fit = policy.evaluate(self.dev, model, self.out)
        for selector in ("latest", "score"):
            name = "heuristic_confidence/" + selector
            self.assertEqual(metric(raw, name), metric(fit, name))
        self.assertEqual(metric(fit, "heuristic_confidence/latest")["calls"], 2.)
        self.assertEqual(metric(fit, "calibrated_confidence/latest")["calls"], 3.)
        self.assertFalse(any("calibrated_confidence" in m["policy"] for m in raw["metrics"]))

    def test_latency_p95_is_calculated_from_stopped_trajectory_prefixes(self):
        rows = [trace("dev:0", "x", [1, 0], seed=i) for i in range(20)]
        for i, r in enumerate(rows):
            r["steps"][0]["latency_s"] = i+1
            r["steps"][1]["latency_s"] = 10
        summary = policy.evaluate(rows, None, self.out)
        self.assertEqual(metric(summary, "first_exec/latest")["p95_latency_s"], 19)
        self.assertEqual(metric(summary, "fixed_1/latest")["p95_latency_s"], 29)
        with (self.out / "policy_metrics.csv").open(encoding="utf-8", newline="") as f:
            self.assertIn("p95_latency_s", csv.DictReader(f).fieldnames)

    def test_zero_repair_horizon_is_a_valid_direct_baseline(self):
        model = policy.fit([trace("train:0", "fit", [1])], self.out)
        summary = policy.evaluate([trace("dev:2", "a", [1])], model, self.out)
        self.assertEqual(summary["contrasts"][0]["delta_ex"], 0)
        self.assertTrue(all(m["calls"] == 1 for m in summary["metrics"]))


if __name__ == "__main__":
    unittest.main()
