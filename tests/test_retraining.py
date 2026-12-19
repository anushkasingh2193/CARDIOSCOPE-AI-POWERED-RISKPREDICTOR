import unittest
from pathlib import Path

import pandas as pd

from cardioscope.core import FEATURE_COLUMNS
from cardioscope.training import prepare_training_data

DATASET = Path(__file__).resolve().parent.parent / "heart_attack_prediction_dataset.csv"


class DatasetPreparationTests(unittest.TestCase):
    def test_training_data_uses_the_same_contract_as_inference(self):
        raw = pd.read_csv(DATASET, nrows=3)

        features, target = prepare_training_data(raw)

        self.assertEqual(FEATURE_COLUMNS, features.columns.tolist())
        self.assertNotIn("Patient ID", features.columns)
        self.assertEqual(raw["Heart Attack Risk"].tolist(), target.tolist())

    def test_training_data_splits_blood_pressure_and_encodes_categories(self):
        raw = pd.read_csv(DATASET, nrows=1)

        features, _ = prepare_training_data(raw)
        first = features.iloc[0]

        self.assertEqual(158, first["Systolic_BP"])
        self.assertEqual(88, first["Diastolic_BP"])
        self.assertEqual(1, first["Sex"])
        self.assertEqual(0, first["Diet"])
        self.assertEqual(0, first["Country"])
        self.assertEqual(5, first["Continent"])
        self.assertEqual(1, first["Hemisphere"])
