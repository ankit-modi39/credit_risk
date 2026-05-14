"""Streamlit demo for the Credit Risk model.

Run from project root:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocess import (  # noqa: E402
    HOME_OWNERSHIP_CATEGORIES,
    LOAN_INTENT_CATEGORIES,
    NUMERIC_SCALE_COLS,
    align_columns,
    encode,
    impute_missing,
)

MODEL_DIR = ROOT / "model"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "xgb_credit_risk.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    with open(MODEL_DIR / "metadata.json") as f:
        metadata = json.load(f)
    return model, scaler, metadata


def predict(payload: dict, model, scaler, metadata) -> tuple[int, float]:
    df = pd.DataFrame([payload])
    df = impute_missing(df, emp_length_median=metadata["emp_length_median"])
    df = encode(df)
    df = align_columns(df)
    df[NUMERIC_SCALE_COLS] = scaler.transform(df[NUMERIC_SCALE_COLS])
    proba = float(model.predict_proba(df)[0, 1])
    pred = int(proba >= 0.5)
    return pred, proba


def main() -> None:
    st.set_page_config(page_title="Credit Risk Predictor", page_icon=":bank:", layout="centered")
    st.title("Credit Risk Predictor")
    st.caption(
        "XGBoost model trained on the public Credit Risk dataset. "
        "Predicts the probability that a loan applicant will default."
    )

    if not (MODEL_DIR / "xgb_credit_risk.joblib").exists():
        st.error(
            "Model artifacts not found. Run `python src/train.py` first to "
            "generate `model/xgb_credit_risk.joblib`, `model/scaler.joblib`, "
            "and `model/metadata.json`."
        )
        return

    model, scaler, metadata = load_artifacts()

    with st.expander("Model performance on held-out test set"):
        m = metadata["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ROC AUC", f"{m['roc_auc']:.3f}")
        c2.metric("Accuracy", f"{m['accuracy']:.3f}")
        c3.metric("Recall (default)", f"{m['recall_default']:.3f}")
        c4.metric("F1 (default)", f"{m['f1_default']:.3f}")

    st.subheader("Applicant details")
    col1, col2 = st.columns(2)
    with col1:
        person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
        person_income = st.number_input("Annual income ($)", min_value=0, value=60_000, step=1_000)
        person_emp_length = st.number_input("Employment length (years)", min_value=0.0, max_value=60.0, value=5.0, step=0.5)
        person_home_ownership = st.selectbox("Home ownership", HOME_OWNERSHIP_CATEGORIES, index=HOME_OWNERSHIP_CATEGORIES.index("RENT"))
        cb_person_cred_hist_length = st.number_input("Credit history length (years)", min_value=0, max_value=50, value=5)
        cb_person_default_on_file = st.selectbox("Prior default on file", ["N", "Y"])
    with col2:
        loan_intent = st.selectbox("Loan intent", LOAN_INTENT_CATEGORIES)
        loan_grade = st.selectbox("Loan grade", ["A", "B", "C", "D", "E", "F", "G"])
        loan_amnt = st.number_input("Loan amount ($)", min_value=500, value=10_000, step=500)
        loan_int_rate = st.number_input("Interest rate (%)", min_value=0.0, max_value=40.0, value=11.0, step=0.1)
        loan_percent_income = st.slider("Loan as % of income", min_value=0.0, max_value=1.0, value=0.15, step=0.01)

    if st.button("Predict default risk", type="primary"):
        payload = {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }
        pred, proba = predict(payload, model, scaler, metadata)

        st.divider()
        if pred == 1:
            st.error(f"High default risk -- probability {proba:.1%}")
        else:
            st.success(f"Low default risk -- probability {proba:.1%}")
        st.progress(min(max(proba, 0.0), 1.0))

        st.caption("Threshold = 0.5. Adjust in production based on business cost of false negatives vs. false positives.")


if __name__ == "__main__":
    main()
