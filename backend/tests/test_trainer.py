"""Unit tests for the scikit-learn training, preprocessing, and inference engine."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.trainer import predict_from_artifact, train_all_models, train_experiment


def test_scaling_prevents_convergence_warning_and_rescues_knn(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    age = rng.integers(20, 65, size=n)
    salary = rng.integers(25_000, 200_000, size=n)
    city = np.where(age > 42, "Chennai", "Mumbai")
    purchased = np.where((salary + (age * 1_500)) > 175_000, "yes", "no")

    df = pd.DataFrame(
        {"age": age, "salary": salary, "city": city, "purchased": purchased}
    )

    artifact = tmp_path / "cls_model.joblib"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = train_experiment(df, "purchased", artifact_path=artifact)

    conv_warnings = [w for w in caught if "ConvergenceWarning" in w.category.__name__]
    assert conv_warnings == []
    assert out["task_type"] == "classification"
    assert set(out["results"].keys()) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN",
    }
    assert out["results"]["KNN"]["accuracy"] >= 0.75
    assert "f1" in out["results"]["Random Forest"]
    assert out["feature_importances"]
    assert artifact.exists()

    pred = predict_from_artifact(
        artifact, {"age": 55, "salary": 185_000, "city": "Chennai"}
    )
    assert pred["prediction"] in {"yes", "no"}
    assert pred["probabilities"] is not None
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.02


def test_regression_autodetection_and_classification_guard(tmp_path):
    rng = np.random.default_rng(7)
    n = 50
    sqft = rng.integers(700, 3200, size=n)
    beds = rng.integers(1, 5, size=n)
    price = (sqft * 145.5) + (beds * 12_000.0) + rng.normal(0, 2500, size=n)

    df = pd.DataFrame({"sqft": sqft, "beds": beds, "price": price})

    artifact = tmp_path / "reg_model.joblib"
    out = train_experiment(df, "price", task_type="auto", artifact_path=artifact)
    assert out["task_type"] == "regression"
    assert out["results"]["Ridge Regression"]["r2"] >= 0.90
    assert "rmse" in out["results"]["Random Forest"]

    pred = predict_from_artifact(artifact, {"sqft": 2000, "beds": 3})
    assert isinstance(pred["prediction"], float)
    assert 200_000 < pred["prediction"] < 450_000

    with pytest.raises(ValueError, match="continuous"):
        train_experiment(df, "price", task_type="classification")


def test_handles_ids_datetimes_booleans_and_missing_features(tmp_path):
    n = 30
    df = pd.DataFrame(
        {
            "student_id": list(range(1, n + 1)),
            "exam_date": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
            "cgpa": [6.5 + (i % 4) * 0.8 if i % 5 != 0 else np.nan for i in range(n)],
            "internship": [i % 2 == 0 for i in range(n)],
            "branch": ["CSE" if i % 2 == 0 else "ECE" if i % 3 != 0 else None for i in range(n)],
            "placed": ["yes" if (i % 4 >= 2 or i % 2 == 0) else "no" for i in range(n)],
        }
    )

    out = train_experiment(df, "placed", artifact_path=tmp_path / "mixed.joblib")
    assert "student_id" in out["dropped_columns"]
    assert "student_id" not in out["feature_columns"]
    assert out["results"]["Random Forest"]["accuracy"] >= 0.5


def test_rejects_single_class_and_tiny_datasets():
    df_one_class = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7], "y": ["yes"] * 7})
    with pytest.raises(ValueError, match="only 1 unique class"):
        train_all_models(df_one_class, "y")

    df_small = pd.DataFrame({"x": [1, 2, 3, 4], "y": ["yes", "no", "yes", "no"]})
    with pytest.raises(ValueError, match="at least 6"):
        train_all_models(df_small, "y")


def test_repo_sample_fifa_csv_trains_without_crashing():
    fifa_csv = (
        Path(__file__).resolve().parent.parent
        / "storage"
        / "datasets"
        / "3_1781967894.511564_FIFA World Cup 2026 Matches.csv"
    )
    if not fifa_csv.exists():
        pytest.skip("Sample local CSV not present in CI workspace")
    df = pd.read_csv(fifa_csv)
    out = train_experiment(df, "Winner")
    assert "Match_ID" in out["dropped_columns"]
    assert out["task_type"] == "classification"
    assert len(out["results"]) == 4
