"""Model contract, preprocessing, and integrity checks for Cardioscope."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "model_metrics.json"
MODEL_PATH = PROJECT_ROOT / "heart_attack_risk_model.pkl"
MODEL_SHA256 = "af6c8efc16a57f9b0a6cc6d3a36585743d77edaf964bf566828af3504eafd79b"

FEATURE_COLUMNS = [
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

SEX_CODES = {"Female": 0, "Male": 1}
DIET_CODES = {"Average": 0, "Healthy": 1, "Unhealthy": 2}
COUNTRY_CODES = {
    country: index
    for index, country in enumerate(
        [
            "Argentina",
            "Australia",
            "Brazil",
            "Canada",
            "China",
            "Colombia",
            "France",
            "Germany",
            "India",
            "Italy",
            "Japan",
            "New Zealand",
            "Nigeria",
            "South Africa",
            "South Korea",
            "Spain",
            "Thailand",
            "United Kingdom",
            "United States",
            "Vietnam",
        ]
    )
}
CONTINENT_CODES = {
    continent: index
    for index, continent in enumerate(
        ["Africa", "Asia", "Australia", "Europe", "North America", "South America"]
    )
}
HEMISPHERE_CODES = {"Northern Hemisphere": 0, "Southern Hemisphere": 1}
COUNTRY_GEOGRAPHY = {
    "Argentina": ("South America", "Southern Hemisphere"),
    "Australia": ("Australia", "Southern Hemisphere"),
    "Brazil": ("South America", "Southern Hemisphere"),
    "Canada": ("North America", "Northern Hemisphere"),
    "China": ("Asia", "Northern Hemisphere"),
    "Colombia": ("South America", "Northern Hemisphere"),
    "France": ("Europe", "Northern Hemisphere"),
    "Germany": ("Europe", "Northern Hemisphere"),
    "India": ("Asia", "Northern Hemisphere"),
    "Italy": ("Europe", "Southern Hemisphere"),
    "Japan": ("Asia", "Northern Hemisphere"),
    "New Zealand": ("Australia", "Southern Hemisphere"),
    "Nigeria": ("Africa", "Northern Hemisphere"),
    "South Africa": ("Africa", "Southern Hemisphere"),
    "South Korea": ("Asia", "Northern Hemisphere"),
    "Spain": ("Europe", "Southern Hemisphere"),
    "Thailand": ("Asia", "Northern Hemisphere"),
    "United Kingdom": ("Europe", "Northern Hemisphere"),
    "United States": ("North America", "Northern Hemisphere"),
    "Vietnam": ("Asia", "Northern Hemisphere"),
}


class ModelIntegrityError(RuntimeError):
    """Raised when the serialized model is missing or has been altered."""


def geography_for_country(country: str) -> tuple[str, str]:
    """Return the dataset-consistent continent and hemisphere for a country."""
    try:
        return COUNTRY_GEOGRAPHY[country]
    except KeyError as error:
        raise ValueError(f"Unsupported country: {country}") from error


def _encode(value: object, mapping: Mapping[str, int], feature: str) -> int:
    try:
        return mapping[str(value)]
    except KeyError as error:
        raise ValueError(f"Unsupported {feature}: {value}") from error


def preprocess_input(input_data: Mapping[str, object]) -> pd.DataFrame:
    """Build one model row using the exact feature contract used during training."""
    data = dict(input_data)
    missing = [
        column
        for column in FEATURE_COLUMNS
        if column not in data and column not in {"Continent", "Hemisphere"}
    ]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    continent, hemisphere = geography_for_country(str(data["Country"]))
    data["Sex"] = _encode(data["Sex"], SEX_CODES, "sex")
    data["Diet"] = _encode(data["Diet"], DIET_CODES, "diet")
    data["Country"] = _encode(data["Country"], COUNTRY_CODES, "country")
    data["Continent"] = CONTINENT_CODES[continent]
    data["Hemisphere"] = HEMISPHERE_CODES[hemisphere]

    return pd.DataFrame([data], columns=FEATURE_COLUMNS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_file(path: Path = MODEL_PATH, expected_sha256: str = MODEL_SHA256) -> Path:
    """Verify that the exact reviewed model artifact is present before deserialization."""
    path = Path(path)
    if not path.is_file():
        raise ModelIntegrityError(
            f"Model file is missing: {path}. Fetch Git LFS objects before starting the app."
        )
    if _sha256(path) != expected_sha256:
        raise ModelIntegrityError(
            "Model checksum verification failed; refusing to deserialize an untrusted file."
        )
    return path


def load_model_metrics(path: Path = METRICS_PATH) -> dict:
    """Load evaluation metadata and verify that it belongs to the pinned model."""
    try:
        metrics = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelIntegrityError(f"Model metadata could not be loaded: {error}") from error
    if metrics.get("model_sha256") != MODEL_SHA256:
        raise ModelIntegrityError("Model metadata does not match the pinned model checksum.")
    return metrics


def load_model(path: Path = MODEL_PATH):
    """Load the checksum-pinned repository model."""
    return joblib.load(verify_model_file(path))
