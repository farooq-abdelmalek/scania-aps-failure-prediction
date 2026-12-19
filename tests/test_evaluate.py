"""Small checks that run without the competition files."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.evaluate import build_model, evaluate, load_training_data


class EvaluationTests(unittest.TestCase):
    def test_exact_threshold_is_negative(self):
        result = evaluate([0, 0, 1, 1], np.array([0.04, 0.05, 0.04, 0.70]))
        self.assertEqual(result["True positives"], 1)
        self.assertEqual(result["False positives"], 1)
        self.assertEqual(result["False negatives"], 1)
        self.assertEqual(result["Balanced accuracy"], 0.5)
        self.assertEqual(result["Reference cost"], 510)

    def test_no_positive_predictions(self):
        result = evaluate([0, 0, 0, 1], np.zeros(4))
        self.assertEqual(result["Precision"], 0)
        self.assertEqual(result["Balanced accuracy"], 0.5)
        self.assertEqual(result["Reference cost"], 500)

    def test_missing_values(self):
        model = build_model()
        model.fit([[0], [1], [np.nan], [3], [4], [5]], [0, 0, 0, 1, 1, 1])
        probabilities = model.predict_proba([[np.nan], [4]])
        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        (self.data / "X_train.csv").write_text("feature\n10\n20\n")
        self.labels = self.data / "y_train.csv"

    def test_encode_aps_as_positive(self):
        self.labels.write_text("Id,Prediction\n0,neg\n1,pos\n")
        _, y = load_training_data(self.data)
        self.assertEqual(y.tolist(), [0, 1])

    def test_reject_out_of_order_ids(self):
        self.labels.write_text("Id,Prediction\n1,neg\n0,pos\n")
        with self.assertRaisesRegex(ValueError, "zero-based"):
            load_training_data(self.data)

    def test_reject_unknown_labels(self):
        self.labels.write_text("Id,Prediction\n0,neg\n1,unknown\n")
        with self.assertRaisesRegex(ValueError, "neg and pos"):
            load_training_data(self.data)
