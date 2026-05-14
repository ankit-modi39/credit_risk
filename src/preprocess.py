"""Reusable preprocessing for the Credit Risk dataset.

Matches the pipeline developed in notebooks/EDA.ipynb so that train-time
and inference-time transformations are identical.
"""

from __future__ import annotations

import pandas as pd


GRADE_MAPPING = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}

HOME_OWNERSHIP_CATEGORIES = ["MORTGAGE", "OTHER", "OWN", "RENT"]
LOAN_INTENT_CATEGORIES = [
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]

NUMERIC_SCALE_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

FEATURE_ORDER = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
    "person_home_ownership_OTHER",
    "person_home_ownership_OWN",
    "person_home_ownership_RENT",
    "loan_intent_EDUCATION",
    "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL",
    "loan_intent_PERSONAL",
    "loan_intent_VENTURE",
]


def impute_missing(df: pd.DataFrame, emp_length_median: float | None = None) -> pd.DataFrame:
    df = df.copy()
    if emp_length_median is None:
        emp_length_median = df["person_emp_length"].median()
    df["person_emp_length"] = df["person_emp_length"].fillna(emp_length_median)
    df["loan_int_rate"] = df.groupby("loan_grade")["loan_int_rate"].transform(
        lambda s: s.fillna(s.median())
    )
    # Fallback for any grade group whose median was NaN.
    df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cb_person_default_on_file"] = df["cb_person_default_on_file"].map({"Y": 1, "N": 0})
    df["loan_grade"] = df["loan_grade"].map(GRADE_MAPPING)

    df["person_home_ownership"] = pd.Categorical(
        df["person_home_ownership"], categories=HOME_OWNERSHIP_CATEGORIES
    )
    df["loan_intent"] = pd.Categorical(
        df["loan_intent"], categories=LOAN_INTENT_CATEGORIES
    )
    df = pd.get_dummies(
        df,
        columns=["person_home_ownership", "loan_intent"],
        drop_first=True,
        dtype=int,
    )
    return df


def remove_outliers(X: pd.DataFrame, y: pd.Series, threshold: int = 2):
    excluded = {"loan_grade", "cb_person_default_on_file"}
    encoded_dummies = [c for c in X.columns if c.startswith(("person_home_ownership_", "loan_intent_"))]
    excluded.update(encoded_dummies)

    numeric_cols = [c for c in X.select_dtypes(include=["float64", "int64"]).columns if c not in excluded]

    flags = pd.DataFrame(index=X.index)
    for col in numeric_cols:
        q1 = X[col].quantile(0.25)
        q3 = X[col].quantile(0.75)
        iqr = q3 - q1
        flags[col] = ~X[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    keep = flags.sum(axis=1) <= threshold
    return X.loc[keep].copy(), y.loc[keep].copy()


def align_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the dataframe matches the expected feature order for the model."""
    for col in FEATURE_ORDER:
        if col not in df.columns:
            df[col] = 0
    return df[FEATURE_ORDER]


def prepare_inference_row(payload: dict) -> pd.DataFrame:
    """Transform a single applicant dict into a model-ready DataFrame."""
    df = pd.DataFrame([payload])
    df = impute_missing(df)
    df = encode(df)
    df = align_columns(df)
    return df
