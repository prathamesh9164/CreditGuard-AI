from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.evaluation import choose_threshold, evaluate, probability_shift
from src.predict import load_artifact, log_summary, read_customer_csv, read_events, safe_csv, score
from src.preprocessing import BILLS, DELAYS, PAYMENTS, FeatureEngineer, RAW_FEATURES, build_pipeline, validate_inputs
from src.train import read_splits

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def customers():
    return pd.read_csv(ROOT / "examples" / "sample_customers.csv")


@pytest.fixture(scope="module")
def artifact():
    return load_artifact()


def test_history_aggregation_and_safe_zero_ratios(customers):
    row = customers.iloc[[0]].copy()
    row[DELAYS] = [0, 1, 2, 0, 0, 3]
    row[BILLS], row[PAYMENTS] = 100., 50.
    engineered = FeatureEngineer().transform(row).iloc[0]
    assert engineered.delayed_months == 3
    assert engineered.average_repayment_delay == 1
    assert engineered.payment_coverage_ratio == 0.5
    row[BILLS], row["monthly_income"] = 0., 0.
    engineered = FeatureEngineer().transform(row).iloc[0]
    assert np.isnan(engineered.payment_coverage_ratio)
    assert np.isnan(engineered.payment_to_income_ratio)
    assert not np.isinf(engineered.drop("employment_type").astype(float)).any()


@pytest.mark.parametrize("column,value", [("monthly_income", -1), ("delay_m1", 1.5),
    ("delay_m2", 0.5), ("credit_limit", np.inf), ("employment_type", "unknown"), ("debt_to_income", "broken")])
def test_invalid_inputs_rejected(customers, column, value):
    customers[column] = customers[column].astype(object)
    customers.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_inputs(customers)


def test_missing_cells_allowed_but_schema_required(customers):
    customers.loc[0, "monthly_income"] = np.nan
    assert pd.isna(validate_inputs(customers).loc[0, "monthly_income"])
    with pytest.raises(ValueError, match="Missing required"):
        validate_inputs(customers.drop(columns="delay_m6"))
    with pytest.raises(ValueError, match="every input missing"):
        validate_inputs(pd.DataFrame([{f: np.nan for f in RAW_FEATURES}]))


def test_caller_cannot_override_engineered_features_or_target(customers, artifact):
    expected, _ = score(customers, artifact)
    customers["payment_coverage_ratio"] = 9999
    customers["default_next_month"] = 1
    actual, _ = score(customers, artifact)
    np.testing.assert_array_equal(expected.default_probability, actual.default_probability)


def test_batch_and_single_predictions_match(customers, artifact):
    batch, _ = score(customers, artifact)
    singles = [score(customers.iloc[[i]], artifact)[0].default_probability.iloc[0] for i in range(len(customers))]
    np.testing.assert_allclose(batch.default_probability, singles, atol=1e-12)
    assert batch.default_probability.between(0, 1).all()
    assert score(customers, artifact, threshold=0)[0].predicted_default.eq(1).all()
    with pytest.raises(ValueError, match="Threshold"):
        score(customers, artifact, threshold=np.nan)


def test_missing_values_and_out_of_range_are_reported(customers, artifact):
    customers.loc[0, "monthly_income"] = np.nan
    customers.loc[1, "credit_limit"] = 1e15
    results, summary = score(customers, artifact)
    assert results.loc[0, "missing_inputs"] >= 1
    assert results.loc[1, "outside_training_range"] >= 1
    assert summary["probability_psi"] is None


def test_serialized_predictions_are_identical(customers, artifact, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    actual, _ = score(customers, load_artifact(path))
    expected, _ = score(customers, artifact)
    pd.testing.assert_frame_equal(expected, actual)


def test_inference_does_not_refit_training_imputation(customers):
    model = build_pipeline(LogisticRegression(max_iter=2000), scale=True)
    y = np.arange(len(customers)) % 2
    model.fit(customers, y)
    before = model.named_steps["preprocessing"].named_transformers_["numeric"].named_steps["imputer"].statistics_.copy()
    changed = customers.copy()
    changed["monthly_income"] = 1e12
    model.predict_proba(changed)
    np.testing.assert_array_equal(before,
        model.named_steps["preprocessing"].named_transformers_["numeric"].named_steps["imputer"].statistics_)


def test_threshold_is_selected_from_validation_probabilities():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.3, 0.4]
    t = choose_threshold(y, p)
    assert t == 0.3
    assert evaluate(y, p, t)["confusion_matrix"] == [[2, 0], [0, 2]]
    assert probability_shift(np.arange(0.05, 1, 0.1), [1] * 10) == pytest.approx(0.)


def test_training_refuses_partition_overlap(customers, tmp_path):
    for name in ["train", "validation", "test"]:
        frame = customers.copy()
        frame["customer_id"] = [f"same-{i}" for i in range(len(frame))]
        frame["default_next_month"] = np.arange(len(frame)) % 2
        frame.to_csv(tmp_path / f"{name}_raw.csv", index=False)
    with pytest.raises(ValueError, match="overlap"):
        read_splits(tmp_path)


def test_csv_duplicates_and_formula_identifiers():
    with pytest.raises(ValueError, match="Duplicate"):
        read_customer_csv("a,a\n1,2\n")
    assert "'=HYPERLINK" in safe_csv(pd.DataFrame({"customer_id": ["=HYPERLINK()"]})).decode()


def test_aggregate_log_does_not_contain_customer_data(customers, artifact, tmp_path):
    customers["customer_id"] = "PRIVATE-CUSTOMER"
    _, summary = score(customers, artifact)
    path = tmp_path / "events.sqlite3"
    log_summary(summary, path)
    events = read_events(path)
    assert events[0]["rows"] == len(customers)
    assert "PRIVATE-CUSTOMER" not in json.dumps(events)
    assert "monthly_income" not in json.dumps(events)
