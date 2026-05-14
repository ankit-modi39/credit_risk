"""Train the final XGBoost credit-risk model and persist artifacts.

Run from project root:
    python src/train.py

Produces:
    model/xgb_credit_risk.joblib   -> fitted XGBClassifier
    model/scaler.joblib            -> fitted StandardScaler
    model/metadata.json            -> feature order, scaled columns, metrics
    visuals/shap_summary.png       -> SHAP global feature-importance plot
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import (  # noqa: E402
    FEATURE_ORDER,
    NUMERIC_SCALE_COLS,
    align_columns,
    encode,
    impute_missing,
    remove_outliers,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "credit_risk_dataset.csv"
MODEL_DIR = ROOT / "model"
VISUALS_DIR = ROOT / "visuals"


def save_shap_summary(model, X_sample: pd.DataFrame, out_path: Path) -> None:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print(f"Loading dataset from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    emp_length_median = float(df["person_emp_length"].median())

    df = impute_missing(df, emp_length_median=emp_length_median)
    df = encode(df)

    y = df["loan_status"]
    X = df.drop(columns=["loan_status"])
    X = align_columns(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train_clean, y_train_clean = remove_outliers(X_train, y_train, threshold=2)
    print(f"Training rows after outlier removal: {len(X_train_clean)} / {len(X_train)}")

    scaler = StandardScaler()
    X_train_clean = X_train_clean.copy()
    X_test = X_test.copy()
    X_train_clean[NUMERIC_SCALE_COLS] = scaler.fit_transform(X_train_clean[NUMERIC_SCALE_COLS])
    X_test[NUMERIC_SCALE_COLS] = scaler.transform(X_test[NUMERIC_SCALE_COLS])

    # The notebook's best generalising configuration: XGBoost with
    # scale_pos_weight ~ class ratio (negatives / positives).
    neg, pos = int((y_train_clean == 0).sum()), int((y_train_clean == 1).sum())
    spw = neg / max(pos, 1)
    print(f"scale_pos_weight = {spw:.2f}")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_clean, y_train_clean)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = float(roc_auc_score(y_test, y_proba))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC AUC: {auc:.4f}")
    print(f"Confusion matrix: {cm}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "xgb_credit_risk.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    sample_size = min(2000, len(X_test))
    sample_idx = rng.choice(len(X_test), size=sample_size, replace=False)
    X_shap = X_test.iloc[sample_idx]
    print(f"Computing SHAP values on {len(X_shap)} test rows ...")
    save_shap_summary(model, X_shap, VISUALS_DIR / "shap_summary.png")
    print(f"Saved SHAP summary plot to {VISUALS_DIR / 'shap_summary.png'}")

    metadata = {
        "feature_order": FEATURE_ORDER,
        "scaled_columns": NUMERIC_SCALE_COLS,
        "emp_length_median": emp_length_median,
        "metrics": {
            "roc_auc": auc,
            "accuracy": report["accuracy"],
            "precision_default": report["1"]["precision"],
            "recall_default": report["1"]["recall"],
            "f1_default": report["1"]["f1-score"],
            "confusion_matrix": cm,
        },
        "model": {
            "type": "XGBClassifier",
            "scale_pos_weight": spw,
        },
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved artifacts to {MODEL_DIR}")


if __name__ == "__main__":
    main()
