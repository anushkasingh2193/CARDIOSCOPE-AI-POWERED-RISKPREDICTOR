"""Retrain Cardioscope with an untouched holdout and print valid evaluation metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

from cardioscope.core import METRICS_PATH, MODEL_PATH
from cardioscope.training import prepare_training_data, split_then_resample

DATASET_PATH = Path(__file__).resolve().parent / "heart_attack_prediction_dataset.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    dataset = pd.read_csv(DATASET_PATH)
    features, target = prepare_training_data(dataset)
    sampler = SMOTE(sampling_strategy="auto", random_state=42)
    train_features, test_features, train_target, test_target = split_then_resample(
        features,
        target,
        sampler,
        test_size=0.2,
        random_state=42,
    )

    random_forest_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "bootstrap": [True, False],
        },
        n_iter=8,
        scoring="roc_auc",
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    xgboost_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
        {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 6, 9],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
        },
        n_iter=8,
        scoring="roc_auc",
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    random_forest_search.fit(train_features, train_target)
    xgboost_search.fit(train_features, train_target)

    model = VotingClassifier(
        estimators=[
            ("rf", random_forest_search.best_estimator_),
            ("xgb", xgboost_search.best_estimator_),
        ],
        voting="soft",
    )
    model.fit(train_features, train_target)

    prediction = model.predict(test_features)
    probability = model.predict_proba(test_features)[:, 1]
    metrics = {
        "accuracy": accuracy_score(test_target, prediction),
        "clinically_validated": False,
        "precision": precision_score(test_target, prediction),
        "recall": recall_score(test_target, prediction),
        "f1": f1_score(test_target, prediction),
        "roc_auc": roc_auc_score(test_target, probability),
        "test_rows": len(test_target),
        "training_rows_after_smote": len(train_target),
        "random_forest_params": random_forest_search.best_params_,
        "xgboost_params": xgboost_search.best_params_,
    }

    temporary_path = MODEL_PATH.with_suffix(".pkl.tmp")
    joblib.dump(model, temporary_path)
    temporary_path.replace(MODEL_PATH)
    metrics["model_sha256"] = sha256(MODEL_PATH)
    serialized_metrics = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    METRICS_PATH.write_text(serialized_metrics, encoding="utf-8")
    print(serialized_metrics, end="")


if __name__ == "__main__":
    main()
