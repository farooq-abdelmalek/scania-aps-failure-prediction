"""Check the published aggregate counts against the reported holdout results."""

import unittest

from scripts.holdout_summary import MATRICES, metrics


class HoldoutSummaryTests(unittest.TestCase):
    def test_class_totals(self):
        for model, (other, aps) in MATRICES.items():
            with self.subTest(model=model):
                self.assertEqual(sum(other), 11783)
                self.assertEqual(sum(aps), 217)

    def test_table_12(self):
        expected = {
            "Logistic regression": (0.9538, 0.9401, 0.9675, 0.3475, 10330),
            "XGBoost": (0.9619, 0.9724, 0.9515, 0.2695, 8720),
            "Random Forest": (0.9676, 0.9770, 0.9583, 0.3016, 7410),
        }
        for model, result in expected.items():
            with self.subTest(model=model):
                actual = metrics(MATRICES[model])
                self.assertEqual(tuple(round(x, 4) for x in actual), result)
