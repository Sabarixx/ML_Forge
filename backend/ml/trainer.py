"""Leak-free scikit-learn training, evaluation, and inference pipeline.

Every preprocessing step (imputation, scaling, one-hot encoding) lives inside a
scikit-learn ``Pipeline`` + ``ColumnTransformer`` and is fitted strictly on the
training split—preventing data leakage, LogisticRegression convergence warnings,
and KNN distance distortion across differently scaled features.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def _is_categorical_or_text(series: pd.Series) -> bool:
    """Return True if a pandas Series holds strings, objects, booleans, or categories."""
    return (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def infer_target_task(series: pd.Series) -> str:
    """Infer whether a target Series represents classification or regression."""
    clean = series.dropna()
    if clean.empty:
        return "classification"

    if _is_categorical_or_text(clean):
        return "classification"

    n_rows = len(clean)
    n_unique = int(clean.nunique())
    if n_unique <= 2:
        return "classification"

    is_float = pd.api.types.is_float_dtype(clean)
    if is_float:
        # Whole-number floats (e.g. 0.0, 1.0, 2.0) with low cardinality are classes.
        all_whole = bool(np.all(np.isclose(clean.to_numpy(dtype=float) % 1.0, 0.0)))
        if not all_whole:
            return "regression"

    min_class_count = int(clean.value_counts().min())
    if n_unique <= 15 and min_class_count >= 2 and (n_unique / n_rows) <= 0.25:
        return "classification"
    if not is_float and n_unique <= 10 and n_rows >= (2 * n_unique) and min_class_count >= 2:
        return "classification"
    return "regression"


def _looks_like_identifier(col_name: str, series: pd.Series) -> bool:
    """Detect monotonic or row-unique ID columns that carry no predictive pattern."""
    n_rows = len(series)
    if n_rows < 10:
        return False
    lowered = col_name.strip().lower()
    is_id_name = (
        lowered in {"id", "row_id", "record_id", "uuid", "index", "unnamed: 0"}
        or lowered.endswith("_id")
        or lowered.startswith("id_")
    )
    if not is_id_name:
        return False
    return int(series.nunique(dropna=True)) >= int(0.95 * n_rows)


def _expand_datetime_features(
    df_x: pd.DataFrame, datetime_cols: list[str], boolean_cols: list[str]
) -> pd.DataFrame:
    """Convert datetime columns to numeric parts and booleans to integers deterministically."""
    work = df_x.copy()
    for col in boolean_cols:
        if col in work.columns:
            # Handle strings like "true"/"false" during live JSON prediction as well.
            if _is_categorical_or_text(work[col]) and not pd.api.types.is_bool_dtype(work[col]):
                work[col] = (
                    work[col].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
                ).astype(float)
            else:
                work[col] = work[col].astype(float)

    for col in datetime_cols:
        if col not in work.columns:
            continue
        parsed = pd.to_datetime(work[col], errors="coerce")
        work[f"{col}__year"] = parsed.dt.year
        work[f"{col}__month"] = parsed.dt.month
        work[f"{col}__day"] = parsed.dt.day
        work[f"{col}__dayofweek"] = parsed.dt.dayofweek
        work = work.drop(columns=[col])
    return work


def _detect_datetime_columns(df_x: pd.DataFrame) -> list[str]:
    """Identify columns stored as datetime64 or unambiguous ISO/date strings."""
    dt_cols: list[str] = []
    for col in df_x.columns:
        ser = df_x[col]
        if pd.api.types.is_datetime64_any_dtype(ser):
            dt_cols.append(col)
            continue
        if _is_categorical_or_text(ser) and not pd.api.types.is_bool_dtype(ser):
            non_null = ser.dropna().astype(str).str.strip()
            if non_null.empty:
                continue
            sample = non_null.head(50)
            # Only treat as date strings if values contain date separators and parse cleanly.
            looks_like_date_str = sample.str.contains(r"[-/]", regex=True).mean() >= 0.8
            if looks_like_date_str:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.9:
                    dt_cols.append(col)
    return dt_cols


def _build_feature_specs(
    raw_x: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]
) -> list[dict[str, Any]]:
    """Build lightweight UI schema metadata so users can run live row predictions."""
    specs: list[dict[str, Any]] = []
    for col in raw_x.columns:
        ser = raw_x[col]
        if col in numeric_cols:
            numeric_ser = pd.to_numeric(ser, errors="coerce").dropna()
            if numeric_ser.empty:
                default_val, min_val, max_val = 0.0, 0.0, 1.0
            else:
                default_val = round(float(numeric_ser.median()), 4)
                min_val = round(float(numeric_ser.min()), 4)
                max_val = round(float(numeric_ser.max()), 4)
            specs.append(
                {
                    "name": col,
                    "kind": "numeric",
                    "default": default_val,
                    "min_value": min_val,
                    "max_value": max_val,
                    "options": [],
                }
            )
        else:
            options = [str(v) for v in ser.dropna().astype(str).value_counts().head(25).index]
            specs.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "default": options[0] if options else "",
                    "min_value": None,
                    "max_value": None,
                    "options": options,
                }
            )
    return specs


def _extract_feature_importances(
    rf_pipeline: Pipeline, categorical_cols: list[str], top_k: int = 10
) -> list[dict[str, float | str]]:
    """Aggregate one-hot column importances back to human-readable source features."""
    preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    model = rf_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return []

    raw_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_
    sorted_cat_cols = sorted(categorical_cols, key=len, reverse=True)

    grouped: dict[str, float] = {}
    for feat_name, score in zip(raw_names, importances):
        clean_name = feat_name.split("__", 1)[-1]
        if (
            "__year" in clean_name
            or "__month" in clean_name
            or "__day" in clean_name
            or "__dayofweek" in clean_name
        ):
            base = clean_name.rsplit("__", 1)[0]
        elif feat_name.startswith("cat__"):
            base = next(
                (col for col in sorted_cat_cols if clean_name.startswith(f"{col}_")),
                clean_name,
            )
        else:
            base = clean_name
        grouped[base] = grouped.get(base, 0.0) + float(score)

    ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        {"feature": name, "importance": round(val, 4)}
        for name, val in ranked
        if math.isfinite(val)
    ]


def _make_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with imputation, scaling, and encoding."""
    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        max_categories=30,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_experiment(
    df: pd.DataFrame,
    target_column: str,
    task_type: str = "auto",
    test_size: float = 0.2,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate 4 scikit-learn pipelines cleanly and persist the winner."""
    if target_column not in df.columns:
        raise ValueError(f"Column '{target_column}' not found in dataset.")

    warnings: list[str] = []
    initial_rows = len(df)
    clean_df = df.dropna(subset=[target_column]).copy()
    dropped_target_na = initial_rows - len(clean_df)
    if dropped_target_na > 0:
        warnings.append(
            f"Dropped {dropped_target_na} row(s) with missing target '{target_column}'."
        )

    if len(clean_df) < 6:
        raise ValueError(
            "Need at least 6 valid non-null target rows to train and evaluate models."
        )

    raw_y = clean_df[target_column].copy()
    resolved_task = infer_target_task(raw_y) if task_type == "auto" else task_type

    if resolved_task == "classification":
        if raw_y.nunique() < 2:
            raise ValueError(
                f"Target column '{target_column}' contains only 1 unique class; need at least 2."
            )
        if _is_categorical_or_text(raw_y) is False and raw_y.nunique() > max(20, int(0.6 * len(raw_y))):
            raise ValueError(
                f"Target '{target_column}' appears continuous ({raw_y.nunique()} distinct numeric values). "
                "Select Task Type = Regression instead of Classification."
            )
    else:
        if _is_categorical_or_text(raw_y):
            numeric_attempt = pd.to_numeric(raw_y, errors="coerce")
            if numeric_attempt.notna().all():
                raw_y = numeric_attempt
            else:
                raise ValueError(
                    f"Target column '{target_column}' contains non-numeric text and cannot be trained as Regression."
                )

    raw_x = clean_df.drop(columns=[target_column]).copy()
    dropped_columns: list[str] = []
    usable_cols: list[str] = []

    for col in raw_x.columns:
        ser = raw_x[col]
        if ser.dropna().empty or int(ser.nunique(dropna=True)) <= 1:
            dropped_columns.append(col)
            continue
        if _looks_like_identifier(col, ser):
            dropped_columns.append(col)
            continue
        usable_cols.append(col)

    if not usable_cols:
        raise ValueError(
            "No usable feature columns remain after dropping empty, constant, or ID columns."
        )

    if dropped_columns:
        warnings.append(
            f"Automatically excluded non-predictive column(s): {', '.join(dropped_columns)}."
        )

    raw_x = raw_x[usable_cols].copy()
    datetime_cols = _detect_datetime_columns(raw_x)
    boolean_cols = [col for col in raw_x.columns if pd.api.types.is_bool_dtype(raw_x[col])]

    # Capture user-facing feature specs from pre-expanded columns for live prediction forms.
    pre_numeric_cols = [
        col
        for col in raw_x.columns
        if col not in datetime_cols and pd.api.types.is_numeric_dtype(raw_x[col])
    ]
    pre_categorical_cols = [
        col for col in raw_x.columns if col not in pre_numeric_cols
    ]
    feature_specs = _build_feature_specs(raw_x, pre_numeric_cols, pre_categorical_cols)

    x_transformed = _expand_datetime_features(raw_x, datetime_cols, boolean_cols)
    num_cols = [
        col for col in x_transformed.columns if pd.api.types.is_numeric_dtype(x_transformed[col])
    ]
    cat_cols = [col for col in x_transformed.columns if col not in num_cols]
    for col in cat_cols:
        x_transformed[col] = x_transformed[col].where(x_transformed[col].notna(), np.nan)
        mask = x_transformed[col].notna()
        x_transformed.loc[mask, col] = x_transformed.loc[mask, col].astype(str)

    label_encoder: LabelEncoder | None = None
    if resolved_task == "classification":
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(raw_y.astype(str))
        class_counts = pd.Series(y_encoded).value_counts()
        min_class_count = int(class_counts.min())
        n_classes = len(class_counts)
        n_test = max(1, int(round(len(y_encoded) * test_size)))
        n_train = len(y_encoded) - n_test

        can_stratify = min_class_count >= 2 and n_test >= n_classes and n_train >= n_classes
        if not can_stratify:
            warnings.append(
                "Used unstratified split because at least one target class has fewer than 2 samples or too few test rows."
            )

        x_train, x_test, y_train, y_test = train_test_split(
            x_transformed,
            y_encoded,
            test_size=test_size,
            random_state=42,
            stratify=y_encoded if can_stratify else None,
        )

        # Ensure every class seen during test also has valid support and KNN k <= n_train.
        n_neighbors = max(1, min(5, len(x_train)))
        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=n_neighbors),
        }
        primary_metric = "f1"
    else:
        y_encoded = raw_y.to_numpy(dtype=float)
        x_train, x_test, y_train, y_test = train_test_split(
            x_transformed, y_encoded, test_size=test_size, random_state=42
        )
        n_neighbors = max(1, min(5, len(x_train)))
        candidates = {
            "Ridge Regression": Ridge(random_state=42),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "KNN": KNeighborsRegressor(n_neighbors=n_neighbors),
        }
        primary_metric = "r2"

    results: dict[str, dict[str, float]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    # Compute CV folds safely without crashing on small/rare-class datasets.
    cv_splitter = None
    if len(x_transformed) >= 12:
        if resolved_task == "classification":
            min_cls = int(pd.Series(y_encoded).value_counts().min())
            if min_cls >= 3:
                cv_splitter = StratifiedKFold(
                    n_splits=min(5, min_cls), shuffle=True, random_state=42
                )
        else:
            cv_splitter = KFold(
                n_splits=min(5, max(2, len(x_transformed) // 4)),
                shuffle=True,
                random_state=42,
            )

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(num_cols, cat_cols)),
                ("model", clone(estimator)),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        cv_mean: float | None = None
        if cv_splitter is not None:
            try:
                scoring = "accuracy" if resolved_task == "classification" else "r2"
                cv_pipe = Pipeline(
                    steps=[
                        ("preprocessor", _make_preprocessor(num_cols, cat_cols)),
                        ("model", clone(estimator)),
                    ]
                )
                scores = cross_val_score(
                    cv_pipe, x_transformed, y_encoded, cv=cv_splitter, scoring=scoring
                )
                mean_val = float(np.nanmean(scores))
                if math.isfinite(mean_val):
                    cv_mean = round(mean_val, 4)
            except Exception:
                cv_mean = None

        if resolved_task == "classification":
            metrics: dict[str, float] = {
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(
                    float(precision_score(y_test, preds, average="weighted", zero_division=0)),
                    4,
                ),
                "recall": round(
                    float(recall_score(y_test, preds, average="weighted", zero_division=0)),
                    4,
                ),
                "f1": round(
                    float(f1_score(y_test, preds, average="weighted", zero_division=0)),
                    4,
                ),
                "train_time_ms": elapsed_ms,
            }
            if cv_mean is not None:
                metrics["cv_score"] = cv_mean
        else:
            r2_val = float(r2_score(y_test, preds))
            metrics = {
                "r2": round(r2_val if math.isfinite(r2_val) else 0.0, 4),
                "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "train_time_ms": elapsed_ms,
            }
            if cv_mean is not None:
                metrics["cv_score"] = cv_mean

        results[name] = metrics
        trained_pipelines[name] = pipe

    best_model = max(
        results.keys(),
        key=lambda m: (
            results[m].get(primary_metric, float("-inf")),
            results[m].get("accuracy", results[m].get("cv_score", float("-inf"))),
        ),
    )

    feature_importances = _extract_feature_importances(
        trained_pipelines["Random Forest"], cat_cols
    )

    if artifact_path is not None:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        # Refit winning pipeline on full clean data for optimal live prediction quality.
        best_pipe_full = Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(num_cols, cat_cols)),
                ("model", clone(candidates[best_model])),
            ]
        )
        best_pipe_full.fit(x_transformed, y_encoded)
        bundle = {
            "pipeline": best_pipe_full,
            "model_name": best_model,
            "task_type": resolved_task,
            "target_column": target_column,
            "feature_columns": usable_cols,
            "datetime_columns": datetime_cols,
            "boolean_columns": boolean_cols,
            "numeric_columns": num_cols,
            "categorical_columns": cat_cols,
            "label_encoder": label_encoder,
        }
        joblib.dump(bundle, artifact_path)

    return {
        "task_type": resolved_task,
        "best_model": best_model,
        "primary_metric": primary_metric,
        "results": results,
        "feature_columns": usable_cols,
        "dropped_columns": dropped_columns,
        "feature_importances": feature_importances,
        "feature_specs": feature_specs,
        "warnings": warnings,
    }


def train_all_models(df: pd.DataFrame, target_column: str) -> dict[str, dict[str, float]]:
    """Backward-compatible helper returning only the per-model metric mapping."""
    output = train_experiment(df=df, target_column=target_column, task_type="auto")
    return output["results"]


def predict_from_artifact(artifact_path: Path, features: dict[str, Any]) -> dict[str, Any]:
    """Load a persisted experiment bundle and score a single feature dictionary."""
    bundle = joblib.load(artifact_path)
    feature_columns: list[str] = bundle["feature_columns"]
    datetime_columns: list[str] = bundle["datetime_columns"]
    boolean_columns: list[str] = bundle["boolean_columns"]
    categorical_columns: list[str] = bundle["categorical_columns"]
    pipeline: Pipeline = bundle["pipeline"]
    task_type: str = bundle["task_type"]
    label_encoder: LabelEncoder | None = bundle["label_encoder"]

    row_data: dict[str, Any] = {}
    for col in feature_columns:
        val = features.get(col)
        if val == "":
            val = np.nan
        row_data[col] = val

    raw_row = pd.DataFrame([row_data])
    prepared = _expand_datetime_features(raw_row, datetime_columns, boolean_columns)
    for col in prepared.columns:
        if col in categorical_columns:
            prepared[col] = prepared[col].where(prepared[col].notna(), np.nan)
            mask = prepared[col].notna()
            prepared.loc[mask, col] = prepared.loc[mask, col].astype(str)
        else:
            prepared[col] = pd.to_numeric(prepared[col], errors="coerce")

    raw_pred = pipeline.predict(prepared)[0]
    probabilities: dict[str, float] | None = None

    if task_type == "classification" and label_encoder is not None:
        prediction_value: Any = label_encoder.inverse_transform([int(raw_pred)])[0]
        if hasattr(prediction_value, "item"):
            prediction_value = prediction_value.item()
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(prepared)[0]
            classes = [
                label_encoder.inverse_transform([idx])[0] for idx in range(len(probs))
            ]
            probabilities = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}
    else:
        prediction_value = round(float(raw_pred), 4)

    return {
        "model_name": bundle["model_name"],
        "task_type": task_type,
        "target_column": bundle["target_column"],
        "prediction": prediction_value,
        "probabilities": probabilities,
    }
