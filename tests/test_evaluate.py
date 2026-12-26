import math
import unittest

import numpy as np

import importlib.util
from pathlib import Path


def load_helper(name):
    location = Path(__file__).resolve().parents[1] / "code" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = load_helper("evaluate")


class EvaluationTests(unittest.TestCase):
    def test_metrics_are_on_the_original_price_scale(self):
        actual = np.array([100.0, 200.0])
        predicted = np.array([110.0, 180.0])
        for transformed in (False, True):
            with self.subTest(log_transformed=transformed):
                truth = np.log1p(actual) if transformed else actual
                guess = np.log1p(predicted) if transformed else predicted
                metrics = evaluation.evaluate_model(truth, guess, log_transformed=transformed)
                for observed, expected in zip(metrics, (250.0, math.sqrt(250), 15.0, 0.90)):
                    self.assertAlmostEqual(observed, expected, places=9)

    def test_perfect_predictions_have_zero_error_in_both_modes(self):
        for transformed in (False, True):
            with self.subTest(log_transformed=transformed):
                values = np.log1p([100.0, 200.0]) if transformed else [100.0, 200.0]
                self.assertEqual(evaluation.evaluate_model(values, values,
                                 log_transformed=transformed), (0.0, 0.0, 0.0, 1.0))

    def test_stored_metrics_use_the_same_original_price_scale(self):
        results = []
        evaluation.evaluate_and_store(results, "synthetic", "log prices", np.log1p([100, 200]),
                                      np.log1p([110, 180]))
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0]["MSE"], 250.0)
        self.assertAlmostEqual(results[0]["R2"], 0.90)
