"""Leakage-safe helpers used by the model-development notebook."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from cardioscope.core import (
    CONTINENT_CODES,
    COUNTRY_CODES,
    DIET_CODES,
    FEATURE_COLUMNS,
    HEMISPHERE_CODES,
    SEX_CODES,
)


def prepare_training_data(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Transform the raw dataset into the same 25-feature contract used at inference."""
    data = dataset.copy()
    required = {"Blood Pressure", "Heart Attack Risk", *FEATURE_COLUMNS}
    required.discard("Systolic_BP")
    required.discard("Diastolic_BP")
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    blood_pressure = data.pop("Blood Pressure").str.split("/", expand=True)
    data["Systolic_BP"] = pd.to_numeric(blood_pressure[0])
    data["Diastolic_BP"] = pd.to_numeric(blood_pressure[1])
    target = data.pop("Heart Attack Risk").astype(int)
    data.drop(columns=["Patient ID"], inplace=True, errors="ignore")

    encodings = {
        "Sex": SEX_CODES,
        "Diet": DIET_CODES,
        "Country": COUNTRY_CODES,
        "Continent": CONTINENT_CODES,
        "Hemisphere": HEMISPHERE_CODES,
    }
    for column, mapping in encodings.items():
        data[column] = data[column].map(mapping)
        if data[column].isna().any():
            raise ValueError(f"Dataset contains an unsupported {column} value")

    return data[FEATURE_COLUMNS], target


def split_then_resample(
    features: Any,
    target: Any,
    sampler: Any,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split untouched observations first, then resample only the training partition."""
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    train_features, train_target = sampler.fit_resample(train_features, train_target)
    return train_features, test_features, train_target, test_target
