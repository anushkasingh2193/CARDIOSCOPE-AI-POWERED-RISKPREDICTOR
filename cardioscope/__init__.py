"""Cardioscope prediction support package."""

from .core import FEATURE_COLUMNS as FEATURE_COLUMNS
from .core import preprocess_input as preprocess_input

__all__ = ["FEATURE_COLUMNS", "preprocess_input"]
