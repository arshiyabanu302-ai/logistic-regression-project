"""Flask web application for Insurance Purchase Prediction using Logistic Regression."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

app = Flask(__name__)


def load_artifacts():
    """Load the trained insurance model and metadata from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained insurance model not found at {MODEL_PATH}. Run train_model.py first."
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {METADATA_PATH}. Run train_model.py first."
        )

    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


MODEL, METADATA = load_artifacts()


def parse_and_validate_age(payload: dict) -> tuple[float | None, str | None]:
    """Validate incoming age input from the prediction request."""
    if not isinstance(payload, dict) or "age" not in payload:
        return None, "Please enter an age value."

    raw_age = payload.get("age")
    if raw_age is None or str(raw_age).strip() == "":
        return None, "Age cannot be empty. Please enter a number between 1 and 120."

    try:
        age_value = float(raw_age)
    except (TypeError, ValueError):
        return None, "Age must be a valid number (for example, 35)."

    if math.isnan(age_value) or math.isinf(age_value):
        return None, "Age must be a finite number."

    if age_value < 1 or age_value > 120:
        return None, "Please enter a realistic age between 1 and 120 years."

    return age_value, None


@app.route("/", methods=["GET"])
def home():
    """Render the main prediction dashboard."""
    return render_template("index.html", metadata=METADATA)


@app.route("/health", methods=["GET"])
def health():
    """Return service and model health information."""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": MODEL is not None,
            "features": METADATA.get("input_features", []),
            "target": METADATA.get("target_column"),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Validate user input, predict insurance purchase, and return probabilities."""
    payload = request.get_json(silent=True)
    if payload is None:
        return (
            jsonify(
                {
                    "error": "Invalid request format. Please submit JSON data with an 'age' field."
                }
            ),
            400,
        )

    age_value, error_message = parse_and_validate_age(payload)
    if error_message:
        return jsonify({"error": error_message}), 400

    input_df = pd.DataFrame([{"age": age_value}])
    prediction = int(MODEL.predict(input_df)[0])

    probabilities = None
    confidence = None
    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(input_df)[0]
        classes = [int(c) for c in MODEL.classes_]
        prob_map = {str(cls): round(float(prob) * 100, 2) for cls, prob in zip(classes, probs)}
        probabilities = {
            "not_buy": prob_map.get("0", 0.0),
            "buy": prob_map.get("1", 0.0),
        }
        confidence = probabilities["buy"] if prediction == 1 else probabilities["not_buy"]

    label = (
        "Likely to Buy Insurance"
        if prediction == 1
        else "Unlikely to Buy Insurance"
    )

    age_stats = METADATA.get("feature_stats", {}).get("age", {})
    min_age = age_stats.get("min")
    max_age = age_stats.get("max")
    range_note = None
    if min_age is not None and max_age is not None:
        if age_value < min_age or age_value > max_age:
            range_note = (
                f"Note: {age_value:g} is outside the training dataset's age range "
                f"({min_age:g} to {max_age:g}), so treat this prediction as an extrapolation."
            )

    return jsonify(
        {
            "age": age_value,
            "prediction": prediction,
            "label": label,
            "probabilities": probabilities,
            "confidence": confidence,
            "range_note": range_note,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
