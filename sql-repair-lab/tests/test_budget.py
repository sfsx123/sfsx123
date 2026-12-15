import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from repairlab.budget import compare, _at


class EqualBudget(unittest.TestCase):
    def test_common_grid(self):
        def summary(tokens, ex):
            metrics = [dict(policy='fixed_0/latest', tokens=100, ex=0.20)]
            for selector in ('latest', 'vote', 'score'):
                metrics.append(dict(policy='fixed_1/'+selector, tokens=tokens, ex=ex))
            return dict(coverage=dict(horizon=1), metrics=metrics)
        with TemporaryDirectory() as folder:
            rows = compare({'repair': summary(300, .60), 'resample': summary(200, .35)},
                           Path(folder))
        self.assertEqual(len(rows), 6)
        for row in rows:
            if row['expected_tokens'] == 200:
                self.assertEqual(row['repair_weight_high'], .5)
                self.assertAlmostEqual(row['repair_ex'], .4)
                self.assertAlmostEqual(row['delta_ex'], .05)
            else:
                self.assertEqual(row['expected_tokens'], 100)
                self.assertEqual(row['delta_ex'], 0.)

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            _at([dict(tokens=100, ex=0.3, policy='fixed_0/latest')], 101)
