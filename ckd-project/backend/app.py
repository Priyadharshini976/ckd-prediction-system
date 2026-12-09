
"""
Flask API + static file server for the CKD screening app.

Run:
    python app.py

Open:
    http://127.0.0.1:5000
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from flask import Flask, jsonify, request, send_from_directory

from features import CATEGORY_MAPS, FEATURES, FEATURE_NAMES


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
FRONTEND = BASE.parent / "frontend"

app = Flask(
    __name__,
    static_folder=str(FRONTEND),
    static_url_path=""
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

model = None

model_path = MODEL_DIR / "xgb_model.joblib"

if model_path.exists():
    try:
        model = joblib.load(model_path)
        print("XGBoost model loaded successfully!")
    except Exception as e:
        print("Error loading model:", e)
else:
    print("WARNING: No trained model found.")
    print("Run python train_model.py first.")


# --------------------------------------------------
# FEATURE CONFIGURATION
# --------------------------------------------------

LABELS = {f["name"]: f["label"] for f in FEATURES}
SPEC = {f["name"]: f for f in FEATURES}


# --------------------------------------------------
# BUILD INPUT DATA
# --------------------------------------------------

def build_row(payload):
    """
    Validate user input and return:
    1. DataFrame containing input features
    2. List of provided feature names
    """

    if not isinstance(payload, dict):
        raise ValueError("Invalid input data.")

    row = {}
    provided = []

    for name in FEATURE_NAMES:

        raw = payload.get(name)

        if raw is None or str(raw).strip() == "":
            row[name] = np.nan
            continue

        spec = SPEC[name]

        if spec["type"] == "number":

            try:
                val = float(raw)
            except (ValueError, TypeError):
                raise ValueError(
                    f"{spec['label']} must be a number"
                )

            if not np.isfinite(val):
                raise ValueError(
                    f"{spec['label']} must be a valid number"
                )

            if (
                spec["min"] is not None
                and val < spec["min"]
            ) or (
                spec["max"] is not None
                and val > spec["max"]
            ):
                raise ValueError(
                    f"{spec['label']} must be between "
                    f"{spec['min']} and {spec['max']}"
                )

            row[name] = val

        else:

            key = str(raw).strip().lower()

            if key not in CATEGORY_MAPS[name]:
                raise ValueError(
                    f"{spec['label']} must be one of "
                    f"{spec['options']}"
                )

            row[name] = CATEGORY_MAPS[name][key]

        provided.append(name)

    if len(provided) < 3:
        raise ValueError(
            "Please fill in at least 3 fields "
            "(more fields give a better estimate)."
        )

    df = pd.DataFrame(
        [row],
        columns=FEATURE_NAMES
    )

    return df, provided


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.get("/")
def index():

    return send_from_directory(
        FRONTEND,
        "index.html"
    )


# --------------------------------------------------
# HEALTH CHECK API
# --------------------------------------------------

@app.get("/api/health")
def health():

    return jsonify(
        status="ok",
        model_loaded=model is not None
    )


# --------------------------------------------------
# FEATURE SCHEMA API
# --------------------------------------------------

@app.get("/api/schema")
def schema():

    return jsonify(FEATURES)


# --------------------------------------------------
# MODEL METRICS API
# --------------------------------------------------

@app.get("/api/metrics")
def metrics():

    metrics_path = MODEL_DIR / "metrics.json"
    importance_path = MODEL_DIR / "feature_importance.json"

    if not metrics_path.exists():
        return jsonify(
            error="Model not trained yet"
        ), 404

    if not importance_path.exists():
        return jsonify(
            error="Feature importance file not found"
        ), 404

    data = json.loads(
        metrics_path.read_text(encoding="utf-8")
    )

    data["importance"] = json.loads(
        importance_path.read_text(encoding="utf-8")
    )

    return jsonify(data)


# --------------------------------------------------
# CKD PREDICTION API
# --------------------------------------------------

@app.post("/api/predict")
def predict():

    if model is None:
        return jsonify(
            error="Model not trained yet. Run train_model.py"
        ), 503

    payload = request.get_json(
        force=True,
        silent=True
    ) or {}

    try:

        df, provided = build_row(payload)

    except ValueError as e:

        return jsonify(
            error=str(e)
        ), 400

    try:

        # Predict CKD probability
        prob = float(
            model.predict_proba(df)[0][1]
        )

        # Determine risk level
        level = (
            "Low" if prob < 0.30
            else "Moderate" if prob < 0.70
            else "High"
        )

        # Determine prediction
        prediction = (
            "CKD" if prob >= 0.5
            else "Not CKD"
        )

        # ------------------------------------------
        # FEATURE CONTRIBUTION / EXPLANATION
        # ------------------------------------------

        factors = []

        try:

            contribs = model.get_booster().predict(
                xgb.DMatrix(df),
                pred_contribs=True
            )[0][:-1]

            ranked = sorted(
                zip(FEATURE_NAMES, contribs),
                key=lambda t: -abs(t[1])
            )

            for name, contribution in ranked:

                if name in provided and abs(contribution) > 1e-6:

                    factors.append({
                        "feature": LABELS[name],
                        "effect": (
                            "raises risk"
                            if contribution > 0
                            else "lowers risk"
                        ),
                        "strength": round(
                            abs(float(contribution)), 3
                        )
                    })

                if len(factors) == 5:
                    break

        except Exception as e:

            print("Feature explanation error:", e)

        # ------------------------------------------
        # RETURN PREDICTION RESULT
        # ------------------------------------------

        return jsonify(
            probability=round(prob, 4),
            prediction=prediction,
            risk_level=level,
            fields_used=len(provided),
            top_factors=factors
        )

    except Exception as e:

        print("Prediction error:", e)

        return jsonify(
            error="Prediction failed. Please check the input data."
        ), 500


# --------------------------------------------------
# RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    import os

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )