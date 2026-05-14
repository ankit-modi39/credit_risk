# Credit Risk Prediction

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Model](https://img.shields.io/badge/model-XGBoost-orange)
![App](https://img.shields.io/badge/demo-Streamlit-red)

End-to-end machine learning project that predicts the probability of a loan applicant defaulting, using the public **Credit Risk Dataset** (~32k applicants, 12 features). The project covers exploratory analysis, preprocessing, handling class imbalance, model comparison, hyperparameter tuning, SHAP-based explainability, and a Streamlit demo app.

## Highlights

- **Data**: 32,581 applicants, target `loan_status` (~22% default rate -> imbalanced).
- **Pipeline**: median / group-wise imputation, label + one-hot encoding, IQR outlier filtering, standard scaling.
- **Class imbalance** handled via three strategies (class weights, SMOTE, `scale_pos_weight`) and compared.
- **Models compared**: Logistic Regression, Random Forest, XGBoost, Stacking (RF + XGB -> LR).
- **Tuning**: `GridSearchCV` and `RandomizedSearchCV` with F1 as the scoring metric.
- **Explainability**: SHAP values for global feature importance.
- **Deployment**: Streamlit app that loads the trained model and produces real-time predictions.

## Results

XGBoost with `scale_pos_weight` set to the class ratio was the strongest single model. Headline numbers below come from `src/train.py` on a stratified 80/20 split (`random_state=42`); the comparison rows come from `notebooks/EDA.ipynb`.

| Model                              | Accuracy | Recall (default) | F1 (default) | ROC AUC  |
| ---------------------------------- | -------- | ---------------- | ------------ | -------- |
| Logistic Regression                | 0.85     | 0.51             | 0.61         | 0.86     |
| LR + class weights (GridSearchCV)  | 0.84     | 0.67             | 0.65         | 0.87     |
| Random Forest + SMOTE              | 0.86     | 0.67             | 0.67         | 0.87     |
| **XGBoost (`scale_pos_weight`)**   | **0.92** | **0.81**         | **0.82**     | **0.95** |
| Stacking (RF + XGB -> LR)          | 0.93     | 0.73             | 0.79         | 0.94     |

The exact numbers from the latest `src/train.py` run are persisted to [model/metadata.json](model/metadata.json).

### Global feature importance (SHAP)

![SHAP summary plot](visuals/shap_summary.png)

`loan_percent_income`, `loan_int_rate`, and `person_income` dominate the model's decisions, with `loan_grade` and `person_home_ownership_RENT` next — consistent with intuition that affordability and pricing risk drive default probability.

## Project structure

```
credit_risk/
├── app/
│   └── app.py                  # Streamlit prediction UI
├── data/
│   ├── raw/credit_risk_dataset.csv
│   └── processed/
├── model/                      # Saved model + scaler + metadata (created by train.py)
│   └── metadata.json           # Feature order, scaled columns, latest metrics
├── notebooks/
│   └── EDA.ipynb               # Full exploratory analysis + modelling notebook
├── src/
│   ├── preprocess.py           # Reusable preprocessing pipeline
│   └── train.py                # Trains XGBoost, writes artifacts and SHAP plot
├── visuals/
│   ├── correlation_matrix.png
│   └── shap_summary.png
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Quickstart

```bash
# 1. Clone
git clone https://github.com/ankit-modi39/credit_risk.git
cd credit_risk

# 2. Create a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (writes artifacts to model/ and SHAP plot to visuals/)
python src/train.py

# 5. Launch the Streamlit demo
streamlit run app/app.py
```

## Methodology notes

- **Imputation**. `person_emp_length` is right-skewed -> median imputation. `loan_int_rate` correlates strongly with `loan_grade` -> group-wise median by grade.
- **Outliers**. IQR rule per numeric feature; a row is dropped only if it is an outlier in more than two columns, so we keep most of the data while removing genuinely extreme records.
- **Encoding**. Ordinal mapping for `loan_grade` (A=1 ... G=7); binary mapping for `cb_person_default_on_file`; one-hot for the nominal categoricals (`person_home_ownership`, `loan_intent`).
- **Scaling**. `StandardScaler` fit only on continuous numeric features (after the train/test split) to avoid leakage.
- **Imbalance**. `scale_pos_weight = (#negatives / #positives)` proved more robust than SMOTE: SMOTE inflated recall at the cost of precision and ROC AUC.
- **Metric choice**. F1 on the positive (default) class is the headline metric because false negatives (missed defaulters) are the costliest error type for a lender.

## Tech stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` · `imbalanced-learn` · `shap` · `matplotlib` · `seaborn` · `streamlit`

## Dataset

[Credit Risk Dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset).


## License

[MIT](LICENSE)
