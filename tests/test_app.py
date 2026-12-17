import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.predict import load_artifact, read_customer_csv, safe_csv, score

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"
SAMPLE_CSV = Path(__file__).resolve().parents[1] / "examples" / "sample_customers.csv"
EXPECTED_SCORE_COLUMNS = {
    "row_number", "default_probability", "predicted_default", "review_flag",
    "threshold", "missing_inputs", "outside_training_range", "model_run",
}


def test_app_pages_and_individual_assessment():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert "Understand risk" in app.title[0].value
    app.sidebar.radio[0].set_value("Assess customer").run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert "single_result" in app.session_state
    result = app.session_state["single_result"][0]
    assert EXPECTED_SCORE_COLUMNS <= set(result.columns)
    assert result.default_probability.between(0, 1).all()
    app.sidebar.radio[0].set_value("Batch scoring").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Model evidence").run()
    assert not app.exception


@pytest.mark.parametrize("preset", [
    "Custom",
    "🟢 Prime / Low Risk Profile",
    "🟡 Near-Prime / Moderate Risk Profile",
    "🔴 Subprime / High Risk Profile",
])
def test_individual_assessment_presets(preset):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Assess customer").run()
    app.selectbox[0].set_value(preset).run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert "single_result" in app.session_state
    result = app.session_state["single_result"][0]
    assert len(result) == 1
    assert EXPECTED_SCORE_COLUMNS <= set(result.columns)
    assert result.default_probability.between(0, 1).all()


def test_batch_scoring_upload_flow():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Batch scoring").run()
    assert not app.exception
    assert app.button[0].disabled

    raw_bytes = SAMPLE_CSV.read_bytes()
    batch_df = read_customer_csv(raw_bytes)
    results, summary = score(batch_df, load_artifact())
    assert len(results) == len(batch_df)
    assert EXPECTED_SCORE_COLUMNS <= set(results.columns)
    assert summary["rows"] == len(batch_df)
    assert results.default_probability.between(0, 1).all()
    exported = safe_csv(results)
    assert len(exported) > 0
    assert pd.read_csv(pd.io.common.BytesIO(exported)).shape[0] == len(batch_df)


def test_production_threshold_consistency():
    meta = json.loads((APP.parents[1] / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    artifact = load_artifact()
    assert meta["threshold"] == 0.3185
    assert artifact["metadata"]["threshold"] == meta["threshold"]

    batch_df = read_customer_csv(SAMPLE_CSV.read_bytes())
    batch_res, batch_summary = score(batch_df, artifact)
    single_res, single_summary = score(batch_df.iloc[[0]], artifact)
    assert batch_summary["threshold"] == 0.3185
    assert single_summary["threshold"] == 0.3185
    assert (batch_res["threshold"] == 0.3185).all()
    assert single_res["threshold"].iloc[0] == 0.3185
    assert (batch_res["predicted_default"] == (batch_res["default_probability"] >= 0.3185).astype(int)).all()
    assert single_res["predicted_default"].iloc[0] == int(single_res["default_probability"].iloc[0] >= 0.3185)
