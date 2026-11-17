"""Shared raw-input validation and the feature definitions from notebook 05."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "default_next_month"
EMPLOYMENT_TYPES = ["Salaried", "Self-employed", "Contract", "Business owner", "Unemployed"]
DELAYS = [f"delay_m{i}" for i in range(1, 7)]
BILLS = [f"bill_amt_m{i}" for i in range(1, 7)]
PAYMENTS = [f"payment_amt_m{i}" for i in range(1, 7)]
BASE = ["monthly_income", "employment_type", "credit_limit", "credit_utilization",
        "current_outstanding", "debt_to_income", "num_active_loans", "credit_inquiries_6m",
        "missed_payment_count_12m", "cash_advance_6m", "avg_monthly_spend",
        "num_credit_cards", "transactions_6m"]
RAW_FEATURES = BASE + DELAYS + BILLS + PAYMENTS
NUMERIC_FEATURES = [f for f in RAW_FEATURES if f != "employment_type"]
COUNT_FEATURES = ["num_active_loans", "credit_inquiries_6m", "missed_payment_count_12m",
                  "num_credit_cards", "transactions_6m"] + DELAYS
FEATURES_A = ["monthly_income", "employment_type", "credit_limit", "credit_utilization",
              "current_outstanding", "debt_to_income", "num_active_loans",
              "credit_inquiries_6m", "missed_payment_count_12m", "delay_m1",
              "delayed_months", "average_repayment_delay", "payment_coverage_ratio",
              "cash_advance_6m", "avg_monthly_spend"]
FEATURES_B = FEATURES_A + ["num_credit_cards", "transactions_6m", "payment_to_income_ratio",
                          "payment_coefficient_variation", "repayment_delay_std",
                          "maximum_repayment_delay", "outstanding_to_income_ratio",
                          "credit_inquiry_intensity", "bill_std", "payment_std"]


def validate_inputs(frame):
    """Reject malformed inputs; explicit missing cells use training-fitted imputation."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Provide at least one customer record.")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")
    missing = sorted(set(RAW_FEATURES) - set(frame.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    x = frame[RAW_FEATURES].copy()
    for name in x.columns:
        x[name] = x[name].map(lambda value: np.nan if isinstance(value, str) and not value.strip() else value)
    for name in NUMERIC_FEATURES:
        original = x[name]
        values = pd.to_numeric(original, errors="coerce")
        if (original.notna() & values.isna()).any():
            raise ValueError(f"{name}: use numbers or leave the value blank.")
        if np.isinf(values.to_numpy(dtype=float)).any():
            raise ValueError(f"{name}: infinity is not a valid value.")
        if (values.dropna() < 0).any():
            raise ValueError(f"{name}: negative values are not valid for this synthetic dataset.")
        if name in COUNT_FEATURES and (values.dropna() % 1 != 0).any():
            raise ValueError(f"{name}: use whole numbers.")
        x[name] = values.astype(float)
    x["employment_type"] = x["employment_type"].map(
        lambda v: str(v).strip() if pd.notna(v) else np.nan)
    invalid = set(x["employment_type"].dropna()) - set(EMPLOYMENT_TYPES)
    if invalid:
        raise ValueError("employment_type must be one of: " + ", ".join(EMPLOYMENT_TYPES))
    if x.isna().all(axis=1).any():
        raise ValueError("A customer record cannot have every input missing.")
    return x


def safe_ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.ne(0))).replace([np.inf, -np.inf], np.nan)


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """Stateless: recompute derived inputs instead of trusting caller-supplied ratios."""
    def fit(self, X, y=None):
        validate_inputs(X)
        self.n_features_in_ = len(RAW_FEATURES)
        return self

    def transform(self, X):
        x = validate_inputs(X)
        x["delayed_months"] = x[DELAYS].gt(0).sum(axis=1)
        x["average_repayment_delay"] = x[DELAYS].mean(axis=1)
        x["maximum_repayment_delay"] = x[DELAYS].max(axis=1)
        x["repayment_delay_std"] = x[DELAYS].std(axis=1)
        total_bill = x[BILLS].sum(axis=1, min_count=1)
        total_payment = x[PAYMENTS].sum(axis=1, min_count=1)
        average_payment = x[PAYMENTS].mean(axis=1)
        x["payment_coverage_ratio"] = safe_ratio(total_payment, total_bill)
        x["payment_to_income_ratio"] = safe_ratio(average_payment, x["monthly_income"])
        x["payment_std"] = x[PAYMENTS].std(axis=1)
        x["bill_std"] = x[BILLS].std(axis=1)
        x["payment_coefficient_variation"] = safe_ratio(x["payment_std"], average_payment)
        x["outstanding_to_income_ratio"] = safe_ratio(x["current_outstanding"], x["monthly_income"])
        x["credit_inquiry_intensity"] = x["credit_inquiries_6m"] / 6
        return x


def build_pipeline(classifier, feature_set="A", scale=False):
    features = FEATURES_A if feature_set == "A" else FEATURES_B
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(steps), [f for f in features if f != "employment_type"]),
        ("category", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), ["employment_type"])
    ])
    return Pipeline([("features", FeatureEngineer()), ("preprocessing", preprocess),
                     ("classifier", classifier)])
