"""Flask API + static file server for the CKD screening app.

Run:  python app.py   ->  http://127.0.0.1:5000
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, request, send_from_directory

from features import CATEGORY_MAPS, FEATURES, FEATURE_NAMES

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
FRONTEND = BASE.parent / "frontend"

app = Flask(__name__, static_folder=str(FRONTEND), static_url_path="")

model = None
if (MODEL_DIR / "xgb_model.joblib").exists():
    model = joblib.load(MODEL_DIR / "xgb_model.joblib")
else:
    print("WARNING: no trained model found. Run `python train_model.py` first.")

LABELS = {f["name"]: f["label"] for f in FEATURES}
SPEC = {f["name"]: f for f in FEATURES}


def build_row(payload):
    """Validate user input and return (DataFrame row, list of provided feature names)."""
    row, provided = {}, []
    for name in FEATURE_NAMES:
        raw = payload.get(name)
        if raw is None or str(raw).strip() == "":
            row[name] = np.nan  # missing is fine: XGBoost handles it
            continue
        spec = SPEC[name]
        if spec["type"] == "number":
            try:
                val = float(raw)
            except ValueError:
                raise ValueError(f"{spec['label']} must be a number")
            if (spec["min"] is not None and val < spec["min"]) or (spec["max"] is not None and val > spec["max"]):
                raise ValueError(f"{spec['label']} must be between {spec['min']} and {spec['max']}")
            row[name] = val
        else:
            key = str(raw).lower()
            if key not in CATEGORY_MAPS[name]:
                raise ValueError(f"{spec['label']} must be one of {spec['options']}")
            row[name] = CATEGORY_MAPS[name][key]
        provided.append(name)
    if len(provided) < 3:
        raise ValueError("Please fill in at least 3 fields (more fields give a better estimate).")
    return pd.DataFrame([row], columns=FEATURE_NAMES), provided


@app.get("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model_loaded=model is not None)


@app.get("/api/schema")
def schema():
    return jsonify(FEATURES)


@app.get("/api/metrics")
def metrics():
    path = MODEL_DIR / "metrics.json"
    if not path.exists():
        return jsonify(error="Model not trained yet"), 404
    data = json.loads(path.read_text())
    data["importance"] = json.loads((MODEL_DIR / "feature_importance.json").read_text())
    return jsonify(data)


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify(error="Model not trained yet. Run train_model.py"), 503
    try:
        df, provided = build_row(request.get_json(force=True, silent=True) or {})
    except ValueError as e:
        return jsonify(error=str(e)), 400

    prob = float(model.predict_proba(df)[0][1])
    level = "Low" if prob < 0.30 else "Moderate" if prob < 0.70 else "High"

    # Per-patient explanation: XGBoost's own feature contributions (SHAP-style)
    factors = []
    try:
        contribs = model.get_booster().predict(xgb.DMatrix(df), pred_contribs=True)[0][:-1]
        ranked = sorted(zip(FEATURE_NAMES, contribs), key=lambda t: -abs(t[1]))
        for name, c in ranked:
            if name in provided and abs(c) > 1e-6:
                factors.append({"feature": LABELS[name], "effect": "raises risk" if c > 0 else "lowers risk",
                                "strength": round(abs(float(c)), 3)})
            if len(factors) == 5:
                break
    except Exception as e:  # explanation is a bonus; never fail the prediction
        print("contrib error:", e)

    return jsonify(probability=round(prob, 4), prediction="CKD" if prob >= 0.5 else "Not CKD",
                   risk_level=level, fields_used=len(provided), top_factors=factors)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
