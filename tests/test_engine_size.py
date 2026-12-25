import unittest

import pandas as pd

import importlib.util
from pathlib import Path


def load_helper(name):
    location = Path(__file__).resolve().parents[1] / "code" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preprocessing = load_helper("preprocessing")


class EngineSizeTests(unittest.TestCase):
    def test_liter_units_ignore_case_and_allow_spacing(self):
        for text, expected in (("2.0 l", 2.0), ("1.8L", 1.8), ("5L", 5.0),
                               ("3.5L V6", 3.5), ("engine 2.0 L turbo", 2.0)):
            with self.subTest(text=text):
                self.assertEqual(preprocessing.extract_engine_size(text), expected)

    def test_unrelated_numbers_and_missing_values_are_not_displacements(self):
        for text in (None, float("nan"), pd.NA, "250 hp", "V6", "250 liters", "model5L"):
            with self.subTest(text=text):
                self.assertIsNone(preprocessing.extract_engine_size(text))

    def test_normalized_engine_text_still_produces_a_numeric_feature(self):
        source = pd.DataFrame({"engine": ["3.5L V6", "2.0 l"]})
        normalized = preprocessing.normalize_text_columns(source, ["engine"])
        result = preprocessing.add_engine_size_feature(normalized)
        self.assertEqual(result["engine_size_liters"].tolist(), [3.5, 2.0])
