import hashlib
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cardioscope.core import (
    FEATURE_COLUMNS,
    ModelIntegrityError,
    geography_for_country,
    preprocess_input,
    verify_model_file,
)

EXPECTED_FEATURES = [
    "Age",
    "Sex",
    "Cholesterol",
    "Heart Rate",
    "Diabetes",
    "Family History",
    "Smoking",
    "Obesity",
    "Alcohol Consumption",
    "Exercise Hours Per Week",
    "Diet",
    "Previous Heart Problems",
    "Medication Use",
    "Stress Level",
    "Sedentary Hours Per Day",
    "Income",
    "BMI",
    "Triglycerides",
    "Physical Activity Days Per Week",
    "Sleep Hours Per Day",
    "Country",
    "Continent",
    "Hemisphere",
    "Systolic_BP",
    "Diastolic_BP",
]


def valid_patient():
    return {
        "Age": 50,
        "Sex": "Male",
        "Cholesterol": 200,
        "Heart Rate": 72,
        "Diabetes": 0,
        "Family History": 1,
        "Smoking": 0,
        "Obesity": 0,
        "Alcohol Consumption": 0,
        "Exercise Hours Per Week": 5.0,
        "Diet": "Average",
        "Previous Heart Problems": 0,
        "Medication Use": 0,
        "Stress Level": 5,
        "Sedentary Hours Per Day": 6.0,
        "Income": 100000,
        "BMI": 25.0,
        "Triglycerides": 150,
        "Physical Activity Days Per Week": 3,
        "Sleep Hours Per Day": 7,
        "Country": "India",
        "Systolic_BP": 120,
        "Diastolic_BP": 80,
    }


class PreprocessingTests(unittest.TestCase):
    def test_model_features_match_training_order_without_patient_id(self):
        frame = preprocess_input(valid_patient())

        self.assertEqual(EXPECTED_FEATURES, FEATURE_COLUMNS)
        self.assertEqual(EXPECTED_FEATURES, frame.columns.tolist())
        self.assertNotIn("Patient ID", frame.columns)

    def test_preprocessing_uses_training_encodings_and_derived_geography(self):
        frame = preprocess_input(valid_patient())
        row = frame.iloc[0]

        self.assertEqual(1, row["Sex"])
        self.assertEqual(0, row["Diet"])
        self.assertEqual(8, row["Country"])
        self.assertEqual(1, row["Continent"])
        self.assertEqual(0, row["Hemisphere"])

    def test_preprocessing_does_not_mutate_caller_input(self):
        patient = valid_patient()
        original = patient.copy()

        preprocess_input(patient)

        self.assertEqual(original, patient)

    def test_unknown_country_is_rejected(self):
        patient = valid_patient()
        patient["Country"] = "Atlantis"

        with self.assertRaisesRegex(ValueError, "Unsupported country"):
            preprocess_input(patient)

    def test_country_determines_consistent_geography(self):
        self.assertEqual(("Asia", "Northern Hemisphere"), geography_for_country("India"))
        self.assertEqual(("South America", "Southern Hemisphere"), geography_for_country("Brazil"))


class ModelIntegrityTests(unittest.TestCase):
    def test_matching_model_hash_is_accepted(self):
        payload = b"trusted-model"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            path.write_bytes(payload)

            self.assertEqual(path, verify_model_file(path, expected))

    def test_tampered_model_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            path.write_bytes(b"tampered")

            with self.assertRaisesRegex(ModelIntegrityError, "checksum"):
                verify_model_file(path, "0" * 64)


class ApplicationStartupTests(unittest.TestCase):
    def test_import_does_not_deserialize_model_or_start_ui(self):
        with patch("cardioscope.core.load_model", side_effect=AssertionError("loaded at import")):
            module = importlib.import_module("app")

        self.assertTrue(callable(module.main))
