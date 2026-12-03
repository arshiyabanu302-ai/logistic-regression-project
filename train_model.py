"""Training and evaluation pipeline for the Insurance Prediction Logistic Regression model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "insurance_data (1).csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "insurance_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
TARGET_COLUMN = "bought_insurance"


def validate_target_for_logistic_regression(series: pd.Series) -> tuple[bool, str]:
    """Check whether the target variable is suitable for Logistic Regression."""
    non_null = series.dropna()
    unique_values = non_null.unique()

    if non_null.empty:
        return False, "Target column contains only missing values."

    if pd.api.types.is_float_dtype(non_null):
        is_whole_numbers = np.all(np.isclose(non_null.to_numpy(), np.round(non_null.to_numpy())))
        if not is_whole_numbers or len(unique_values) > 10:
            return (
                False,
                "Target variable appears continuous. Logistic Regression is for discrete "
                "categorical outcomes (such as Yes/No or 0/1), not continuous numbers.",
            )

    if len(unique_values) > 20:
        return (
            False,
            f"Target variable has {len(unique_values)} distinct values and looks continuous. "
            "Use a regression algorithm (e.g., Linear Regression) instead of Logistic Regression.",
        )

    if len(unique_values) < 2:
        return False, "Target variable needs at least 2 distinct classes to train a classifier."

    return True, (
        f"Target column '{series.name}' has {len(unique_values)} discrete classes "
        f"({sorted(unique_values.tolist())}), which is suitable for Logistic Regression."
    )


def build_training_pipeline(
    numeric_features: list[str], categorical_features: list[str]
) -> Pipeline:
    """Create preprocessing + Logistic Regression pipeline."""
    transformers = []

    if numeric_features:
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )


def train_and_evaluate(force_retrain: bool = False) -> None:
    """Inspect dataset, train or reuse model without overwriting, evaluate, and save artifacts."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded dataset: {DATASET_PATH.name} with shape {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' not found in dataset.")

    # Drop rows where the target itself is missing, if any
    df_clean = df.dropna(subset=[TARGET_COLUMN]).copy()
    X = df_clean.drop(columns=[TARGET_COLUMN])
    y = df_clean[TARGET_COLUMN]

    suitable, reason = validate_target_for_logistic_regression(y)
    print(f"Target suitability check: {reason}")
    if not suitable:
        raise ValueError(reason)

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    print(f"Input features: {X.columns.tolist()}")
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    print(f"Missing values per column:\n{df_clean.isnull().sum().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists() and not force_retrain:
        print(f"Existing trained model found at {MODEL_PATH}. Loading without overwriting.")
        model = joblib.load(MODEL_PATH)
    else:
        model = build_training_pipeline(numeric_features, categorical_features)
        model.fit(X_train, y_train)
        joblib.dump(model, MODEL_PATH)
        print(f"Saved trained model to: {MODEL_PATH}")

    y_pred = model.predict(X_test)
    labels = sorted(y.unique().tolist())

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

    print("\n--- Model Evaluation (Test Set) ---")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"Confusion Matrix (labels {labels}): {cm}")

    feature_stats = {}
    for col in numeric_features:
        feature_stats[col] = {
            "type": "numeric",
            "min": float(df_clean[col].min()),
            "max": float(df_clean[col].max()),
            "mean": round(float(df_clean[col].mean()), 2),
        }
    for col in categorical_features:
        feature_stats[col] = {
            "type": "categorical",
            "categories": sorted(df_clean[col].dropna().unique().tolist()),
        }

    metadata = {
        "dataset_name": DATASET_PATH.name,
        "total_rows": int(len(df_clean)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target_column": TARGET_COLUMN,
        "target_classes": [int(v) if isinstance(v, (np.integer, int)) else v for v in labels],
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "input_features": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "missing_values_count": int(df.isnull().sum().sum()),
        "feature_stats": feature_stats,
        "supports_proba": bool(hasattr(model, "predict_proba")),
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,
            "labels": [int(v) if isinstance(v, (np.integer, int)) else v for v in labels],
        },
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Insurance Logistic Regression model.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain and overwrite models/insurance_model.joblib if it already exists.",
    )
    args = parser.parse_args()
    train_and_evaluate(force_retrain=args.force)
