"""Train XGBoost (and baselines) on the UCI Chronic Kidney Disease dataset.

Usage:  python train_model.py [path/to/kidney_disease.csv]
Outputs: model/xgb_model.joblib, model/metrics.json, model/feature_importance.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from features import CATEGORY_MAPS, FEATURE_NAMES, NUMERIC

BASE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "kidney_disease.csv"
OUT = BASE / "model"
OUT.mkdir(exist_ok=True)


def load_and_clean(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # Module 1: the raw file has stray tabs/spaces and '?' for missing values
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().replace({"?": np.nan, "": np.nan})
    y = df["classification"].astype("string").str.lower().map({"ckd": 1, "notckd": 0})
    keep = y.notna()
    df, y = df[keep], y[keep].astype(int)
    X = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        X[col] = pd.to_numeric(df[col], errors="coerce")
    for col, mapping in CATEGORY_MAPS.items():
        X[col] = df[col].astype("string").str.lower().map(mapping).astype(float)  # unknown -> NaN (missing)
    return X[FEATURE_NAMES], y


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred) * 100,
        "precision": precision_score(y_test, pred, zero_division=0) * 100,
        "recall": recall_score(y_test, pred, zero_division=0) * 100,
        "f1": f1_score(y_test, pred, zero_division=0) * 100,
        "fpr": (fp / (fp + tn) * 100) if (fp + tn) else 0.0,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    X, y = load_and_clean(DATA)
    print(f"Loaded {len(X)} rows, {X.shape[1]} features, CKD cases: {int(y.sum())}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # Module 2: XGBoost with hyperparameter tuning (handles NaN natively)
    grid = GridSearchCV(
        XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                      eval_metric="logloss", random_state=42),
        {"learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 4, 6], "n_estimators": [100, 200]},
        cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)
    xgb = grid.best_estimator_
    print("Best XGBoost params:", grid.best_params_)

    # Baselines for the comparison table (need imputation, XGBoost does not)
    impute = lambda: SimpleImputer(strategy="median")
    models = {
        "Decision Tree": make_pipeline(impute(), DecisionTreeClassifier(random_state=42)),
        "Random Forest": make_pipeline(impute(), RandomForestClassifier(random_state=42)),
        "SVM": make_pipeline(impute(), StandardScaler(), SVC(kernel="rbf", random_state=42)),
    }
    results = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        results.append({"model": name, **evaluate(m, X_test, y_test)})
    results.append({"model": "XGBoost (Proposed)", **evaluate(xgb, X_test, y_test)})

    # Module 3: save everything the API and frontend need
    joblib.dump(xgb, OUT / "xgb_model.joblib")
    (OUT / "metrics.json").write_text(json.dumps(
        {"results": results, "test_size": int(len(y_test)), "best_params": grid.best_params_}, indent=2))
    imp = sorted(zip(FEATURE_NAMES, xgb.feature_importances_.astype(float)), key=lambda t: -t[1])
    (OUT / "feature_importance.json").write_text(json.dumps(
        [{"feature": f, "importance": v} for f, v in imp], indent=2))

    print(f"\n{'Model':<22}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'FPR':>8}")
    for r in results:
        print(f"{r['model']:<22}{r['accuracy']:>8.2f}{r['precision']:>8.2f}{r['recall']:>8.2f}{r['f1']:>8.2f}{r['fpr']:>8.2f}")
    print("\nSaved model + metrics to", OUT)


if __name__ == "__main__":
    main()
