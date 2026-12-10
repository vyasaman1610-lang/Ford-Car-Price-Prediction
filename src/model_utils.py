"""Data loading, validation, preprocessing, modelling, and prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


REQUIRED_COLUMNS = [
    "model",
    "year",
    "price",
    "transmission",
    "mileage",
    "fuelType",
    "tax",
    "mpg",
    "engineSize",
]
CATEGORICAL_COLUMNS = ["model", "transmission", "fuelType"]
NUMERICAL_COLUMNS = ["year", "mileage", "tax", "mpg", "engineSize"]
FEATURE_COLUMNS = [column for column in REQUIRED_COLUMNS if column != "price"]


@dataclass
class ModelResult:
    name: str
    model: Pipeline
    metrics: Dict[str, float]
    y_test: pd.Series
    predictions: np.ndarray


def load_dataset(source) -> pd.DataFrame:
    """Load a CSV path or an uploaded Streamlit file and validate its schema."""
    if hasattr(source, "seek"):
        source.seek(0)
    df = pd.read_csv(source)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing)
        )

    df = df[REQUIRED_COLUMNS].copy()
    for column in NUMERICAL_COLUMNS + ["price"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].astype("string").fillna("Unknown")
    df = df.dropna(subset=NUMERICAL_COLUMNS + ["price"])
    if df.empty:
        raise ValueError("The CSV does not contain any complete rows after cleaning.")
    return df.reset_index(drop=True)


def _one_hot_encoder() -> OneHotEncoder:
    """Create a version-compatible OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)


def build_one_hot_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERICAL_COLUMNS,
            ),
            (
                "categorical",
                _one_hot_encoder(),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def build_label_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERICAL_COLUMNS,
            ),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                ),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def _adjusted_r2(r2: float, n: int, p: int) -> float:
    if n <= p + 1:
        return float("nan")
    return float(1 - ((1 - r2) * (n - 1)) / (n - p - 1))


def _metrics(y_true: pd.Series, predictions: np.ndarray, feature_count: int) -> Dict[str, float]:
    r2 = float(r2_score(y_true, predictions))
    return {
        "R²": r2,
        "Adjusted R²": _adjusted_r2(r2, len(y_true), feature_count),
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
    }


def train_models(
    df: pd.DataFrame, test_size: float = 0.33, random_state: int = 42
) -> Tuple[ModelResult, ModelResult]:
    """Train both encodings used in the notebook on the same split."""
    X = df[FEATURE_COLUMNS]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    one_hot = build_one_hot_pipeline()
    one_hot.fit(X_train, y_train)
    one_hot_predictions = one_hot.predict(X_test)
    one_hot_feature_count = one_hot.named_steps["preprocessor"].transform(X_test).shape[1]

    label = build_label_pipeline()
    label.fit(X_train, y_train)
    label_predictions = label.predict(X_test)
    label_feature_count = label.named_steps["preprocessor"].transform(X_test).shape[1]

    return (
        ModelResult(
            name="One-hot encoding",
            model=one_hot,
            metrics=_metrics(y_test, one_hot_predictions, one_hot_feature_count),
            y_test=y_test,
            predictions=one_hot_predictions,
        ),
        ModelResult(
            name="Label encoding",
            model=label,
            metrics=_metrics(y_test, label_predictions, label_feature_count),
            y_test=y_test,
            predictions=label_predictions,
        ),
    )


def predict_price(model: Pipeline, values: Dict[str, object]) -> float:
    row = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    return float(model.predict(row)[0])

