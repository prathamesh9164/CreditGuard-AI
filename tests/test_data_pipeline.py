import json

import numpy as np
import pandas as pd
import pytest

from src.data_validate import run_validation, validate_dataset, validate_splits
from src.preprocessing import BILLS, DELAYS, PAYMENTS


def _make_valid_df(rows=30, seed=42):
    rng = np.random.default_rng(seed)
    limits = rng.uniform(50000, 200000, rows).round(2)
    utils = rng.uniform(0.05, 0.85, rows).round(4)
    outstanding = (limits * utils).round(2)
    emp_choices = ["Salaried", "Self-employed", "Contract", "Business owner", "Unemployed"]
    df = pd.DataFrame({
        "customer_id": [f"TEST-{i:04d}" for i in range(rows)],
        "monthly_income": rng.uniform(20000, 120000, rows).round(2),
        "employment_type": [emp_choices[i % len(emp_choices)] for i in range(rows)],
        "credit_limit": limits,
        "credit_utilization": utils,
        "current_outstanding": outstanding,
        "debt_to_income": rng.uniform(0.05, 0.45, rows).round(3),
        "num_active_loans": rng.integers(0, 4, rows),
        "credit_inquiries_6m": rng.integers(0, 4, rows),
        "missed_payment_count_12m": np.full(rows, 2, dtype=int),
        "cash_advance_6m": rng.uniform(0, 5000, rows).round(2),
        "avg_monthly_spend": rng.uniform(3000, 30000, rows).round(2),
        "num_credit_cards": rng.integers(1, 5, rows),
        "transactions_6m": rng.integers(10, 50, rows),
        "default_next_month": ([0, 0, 0, 1] * ((rows // 4) + 1))[:rows],
    })
    for col in DELAYS:
        df[col] = 0
    for col in BILLS:
        df[col] = (outstanding * 0.5).round(2)
    for col in PAYMENTS:
        df[col] = (outstanding * 0.4).round(2)
    return df


def _check_map(report):
    return {c["name"]: c for c in report["checks"]}


def test_valid_synthetic_sample_passes():
    df = _make_valid_df(40)
    report = validate_dataset(df, dataset_label="valid_sample")
    assert report["overall_status"] == "PASS"
    assert all(c["status"] == "PASS" for c in report["checks"])


def test_missing_required_column_fails():
    df = _make_valid_df().drop(columns=["monthly_income"])
    report = validate_dataset(df)
    checks = _check_map(report)
    assert report["overall_status"] == "FAIL"
    assert checks["schema_and_types"]["status"] == "FAIL"
    assert "monthly_income" in checks["schema_and_types"]["details"]["missing_required"]


def test_invalid_target_value_fails():
    df = _make_valid_df()
    df.loc[0, "default_next_month"] = 2
    report = validate_dataset(df)
    checks = _check_map(report)
    assert report["overall_status"] == "FAIL"
    assert checks["target_validity"]["status"] == "FAIL"


def test_duplicate_records_warn():
    df = _make_valid_df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    report = validate_dataset(df)
    checks = _check_map(report)
    assert checks["missingness_and_duplicates"]["status"] == "WARNING"
    assert checks["missingness_and_duplicates"]["details"]["exact_duplicate_rows"] == 1


def test_duplicate_customer_ids_warn():
    df = _make_valid_df()
    df.loc[1, "customer_id"] = df.loc[0, "customer_id"]
    report = validate_dataset(df)
    checks = _check_map(report)
    assert checks["missingness_and_duplicates"]["status"] == "WARNING"
    assert checks["missingness_and_duplicates"]["details"]["duplicate_customer_ids"] == 1


def test_negative_numeric_values_fail():
    df = _make_valid_df()
    df.loc[0, "monthly_income"] = -500.0
    report = validate_dataset(df)
    checks = _check_map(report)
    assert report["overall_status"] == "FAIL"
    assert checks["ranges_and_domains"]["status"] == "FAIL"
    assert "monthly_income" in checks["ranges_and_domains"]["details"]["negative_value_columns"]


def test_invalid_categorical_values_warn():
    df = _make_valid_df()
    df.loc[0, "employment_type"] = "self employed"
    report = validate_dataset(df)
    checks = _check_map(report)
    assert checks["ranges_and_domains"]["status"] == "WARNING"
    assert "self employed" in checks["ranges_and_domains"]["details"]["invalid_employment_types"]


def test_utilization_consistency_warning():
    df = _make_valid_df()
    df.loc[0, "credit_utilization"] = 0.99
    df.loc[0, "current_outstanding"] = 1000.0
    df.loc[0, "credit_limit"] = 100000.0
    report = validate_dataset(df)
    checks = _check_map(report)
    assert checks["logical_consistency"]["status"] == "WARNING"
    assert checks["logical_consistency"]["details"]["utilization_vs_balance_limit_mismatch_gt_0_05"] >= 1


def test_target_feature_dominance_warning():
    df = _make_valid_df(40)
    # Make missed_payment_count_12m nearly perfectly separate the target
    df["missed_payment_count_12m"] = np.where(df["default_next_month"] == 1, 5, 0)
    report = validate_dataset(df)
    checks = _check_map(report)
    assert checks["target_feature_diagnostics"]["status"] == "WARNING"
    dom_names = [d["feature"] for d in checks["target_feature_diagnostics"]["details"]["dominant_features"]]
    assert "missed_payment_count_12m" in dom_names


def test_split_customer_id_overlap_fails():
    df = _make_valid_df(30)
    splits = {
        "train": df.iloc[:20].copy(),
        "validation": df.iloc[15:25].copy(),
        "test": df.iloc[25:].copy(),
    }
    chk = validate_splits(splits)
    assert chk["status"] == "FAIL"
    assert chk["details"]["cross_split_id_overlaps"]["train__validation"] == 5


def test_json_and_markdown_report_creation(tmp_path):
    raw_csv = tmp_path / "raw.csv"
    splits_dir = tmp_path / "splits"
    out_dir = tmp_path / "reports"
    splits_dir.mkdir()

    df = _make_valid_df(200)
    df.to_csv(raw_csv, index=False)
    df.iloc[:120].to_csv(splits_dir / "train_raw.csv", index=False)
    df.iloc[120:160].to_csv(splits_dir / "validation_raw.csv", index=False)
    df.iloc[160:].to_csv(splits_dir / "test_raw.csv", index=False)

    report = run_validation(raw_csv, splits_dir=splits_dir, output_dir=out_dir)
    json_path = out_dir / "data_quality_report.json"
    md_path = out_dir / "data_quality_report.md"
    assert json_path.exists()
    assert md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["overall_status"] == report["overall_status"]
    assert loaded["split_integrity"]["status"] in ("PASS", "WARNING")
    assert loaded["split_integrity"]["details"]["cross_split_id_overlaps"] == {}
    assert "Synthetic Data Quality Report" in md_path.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# Synthetic Data Generator Tests (Phase 2C)
# ----------------------------------------------------------------------

from src.data_gen import generate_synthetic_dataset, write_generated_dataset
from src.data_validate import ALL_RAW_COLUMNS
from src.preprocessing import EMPLOYMENT_TYPES, validate_inputs


def test_generator_determinism_same_and_different_seeds():
    df1, _, sha1 = generate_synthetic_dataset(rows=200, seed=42)
    df2, _, sha2 = generate_synthetic_dataset(rows=200, seed=42)
    df3, _, _ = generate_synthetic_dataset(rows=200, seed=99)
    assert sha1 == sha2
    pd.testing.assert_frame_equal(df1, df2)
    assert not df1.equals(df3)


def test_generator_schema_validation_and_uniqueness():
    df, _, _ = generate_synthetic_dataset(rows=500, seed=42)
    assert list(df.columns) == ALL_RAW_COLUMNS
    assert len(df.columns) == 42
    assert df["customer_id"].is_unique
    validated = validate_inputs(df)
    assert len(validated) == 500
    assert df["employment_type"].isin(EMPLOYMENT_TYPES).all()
    assert (df["age"] >= 18).all()
    report = validate_dataset(df, dataset_label="generated_500")
    checks = _check_map(report)
    for name in ["schema_and_types", "target_validity", "missingness_and_duplicates",
                 "ranges_and_domains", "target_feature_diagnostics"]:
        assert checks[name]["status"] == "PASS"
    non_overlimit = {k: v for k, v in checks["logical_consistency"]["details"].items()
                     if k != "outstanding_gt_credit_limit"}
    assert all(v == 0 for v in non_overlimit.values())


def test_generator_utilization_and_delay_consistency():
    df, _, _ = generate_synthetic_dataset(rows=500, seed=7)
    calc_u = df["current_outstanding"] / df["credit_limit"]
    assert (df["credit_utilization"] - calc_u).abs().max() < 0.001
    assert df["credit_utilization"].max() <= 1.25
    delayed_6m = df[DELAYS].gt(0).sum(axis=1)
    assert (delayed_6m <= df["missed_payment_count_12m"]).all()


def test_generator_target_multifactor_and_no_single_dominance():
    df, _, _ = generate_synthetic_dataset(rows=1000, seed=42)
    assert set(df["default_next_month"].unique()) == {0, 1}
    assert 0.14 <= df["default_next_month"].mean() <= 0.26
    report = validate_dataset(df)
    diag = _check_map(report)["target_feature_diagnostics"]
    assert diag["status"] == "PASS"
    assert len(diag["details"]["dominant_features"]) == 0
    top_feats = [d["feature"] for d in diag["details"]["top_10_features"][:5]]
    assert len([d for d in diag["details"]["top_10_features"] if d["single_feature_roc_auc"] >= 0.58]) >= 3
    assert len(top_feats) == 5


def test_generator_noise_disabled_by_default_and_reproducible():
    clean, _, _ = generate_synthetic_dataset(rows=400, seed=42)
    assert clean.isna().sum().sum() == 0
    assert clean.duplicated().sum() == 0

    noisy1, _, _ = generate_synthetic_dataset(rows=400, seed=42, inject_noise=True)
    noisy2, _, _ = generate_synthetic_dataset(rows=400, seed=42, inject_noise=True)
    pd.testing.assert_frame_equal(noisy1, noisy2)
    assert noisy1.isna().sum().sum() > 0


def test_generator_manifest_hashes_and_no_silent_overwrite(tmp_path):
    out1 = tmp_path / "ds1"
    out2 = tmp_path / "ds2"
    csv1, man1_p, m1 = write_generated_dataset(rows=200, seed=42, output_dir=out1, dataset_id="ds")
    csv2, _, m2 = write_generated_dataset(rows=200, seed=42, output_dir=out2, dataset_id="ds")
    assert csv1.exists() and man1_p.exists()
    assert m1["csv_sha256"] == m2["csv_sha256"]
    assert m1["config_sha256"] == m2["config_sha256"]
    assert m1["rows"] == 200 and m1["columns"] == 42
    with pytest.raises(FileExistsError):
        write_generated_dataset(rows=200, seed=42, output_dir=out1, dataset_id="ds")


# ----------------------------------------------------------------------
# Dataset Splitter Tests (Phase 2D)
# ----------------------------------------------------------------------

import hashlib
from src.split_data import split_dataset
from src.train import read_splits


def test_split_reproducibility_same_and_different_seeds(tmp_path):
    csv_path = tmp_path / "src.csv"
    df, _, _ = generate_synthetic_dataset(rows=200, seed=42)
    df.to_csv(csv_path, index=False)

    s1_dir, _, m1 = split_dataset(csv_path, output_dir=tmp_path / "s1", seed=42)
    s2_dir, _, m2 = split_dataset(csv_path, output_dir=tmp_path / "s2", seed=42)
    s3_dir, _, m3 = split_dataset(csv_path, output_dir=tmp_path / "s3", seed=99)

    for part in ["train", "validation", "test"]:
        assert m1["partitions"][part]["sha256"] == m2["partitions"][part]["sha256"]
        assert m1["partitions"][part]["sha256"] != m3["partitions"][part]["sha256"]
        pd.testing.assert_frame_equal(
            pd.read_csv(s1_dir / f"{part}_raw.csv"),
            pd.read_csv(s2_dir / f"{part}_raw.csv"),
        )


def test_split_proportions_stratification_and_zero_overlap(tmp_path):
    csv_path = tmp_path / "src.csv"
    df, _, _ = generate_synthetic_dataset(rows=500, seed=42)
    df.to_csv(csv_path, index=False)

    splits_dir, man_path, manifest = split_dataset(csv_path, output_dir=tmp_path / "splits", seed=42)
    assert man_path.exists()
    assert manifest["customer_id_overlap_verified"] is True
    assert manifest["customer_id_overlap_count"] == 0

    tr = pd.read_csv(splits_dir / "train_raw.csv")
    va = pd.read_csv(splits_dir / "validation_raw.csv")
    te = pd.read_csv(splits_dir / "test_raw.csv")

    assert len(tr) == 350
    assert len(va) == 75
    assert len(te) == 75
    assert len(tr) + len(va) + len(te) == len(df)

    overall_prev = df["default_next_month"].mean()
    for part in [tr, va, te]:
        assert part["customer_id"].is_unique
        assert abs(part["default_next_month"].mean() - overall_prev) < 0.02
        assert list(part.columns) == list(df.columns)

    assert len(set(tr["customer_id"]) & set(va["customer_id"])) == 0
    assert len(set(tr["customer_id"]) & set(te["customer_id"])) == 0
    assert len(set(va["customer_id"]) & set(te["customer_id"])) == 0

    # Compatible with src.train.read_splits()
    loaded = read_splits(splits_dir)
    assert set(loaded.keys()) == {"train", "validation", "test"}


def test_split_manifest_hashes_and_no_silent_overwrite(tmp_path):
    csv_path = tmp_path / "src.csv"
    df, _, _ = generate_synthetic_dataset(rows=100, seed=7)
    df.to_csv(csv_path, index=False)

    splits_dir, man_path, manifest = split_dataset(csv_path, output_dir=tmp_path / "splits", seed=7)
    expected_src_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert manifest["source_csv_sha256"] == expected_src_sha
    for part in ["train", "validation", "test"]:
        part_sha = hashlib.sha256((splits_dir / f"{part}_raw.csv").read_bytes()).hexdigest()
        assert manifest["partitions"][part]["sha256"] == part_sha

    loaded_man = json.loads(man_path.read_text(encoding="utf-8"))
    assert loaded_man["splitter_version"] == manifest["splitter_version"]

    with pytest.raises(FileExistsError):
        split_dataset(csv_path, output_dir=splits_dir, seed=7)


def test_split_invalid_source_rejected(tmp_path):
    df, _, _ = generate_synthetic_dataset(rows=100, seed=42)

    missing_col = tmp_path / "missing_col.csv"
    df.drop(columns=["monthly_income"]).to_csv(missing_col, index=False)
    with pytest.raises(ValueError, match="Missing required"):
        split_dataset(missing_col, output_dir=tmp_path / "o1")

    dup_id = tmp_path / "dup_id.csv"
    df_dup = df.copy()
    df_dup.loc[1, "customer_id"] = df_dup.loc[0, "customer_id"]
    df_dup.to_csv(dup_id, index=False)
    with pytest.raises(ValueError, match="unique"):
        split_dataset(dup_id, output_dir=tmp_path / "o2")

    one_class = tmp_path / "one_class.csv"
    df_one = df.copy()
    df_one["default_next_month"] = 0
    df_one.to_csv(one_class, index=False)
    with pytest.raises(ValueError, match="both binary classes"):
        split_dataset(one_class, output_dir=tmp_path / "o3")

    with pytest.raises(FileNotFoundError):
        split_dataset(tmp_path / "does_not_exist.csv", output_dir=tmp_path / "o4")


# ----------------------------------------------------------------------
# Isolated Experimental Training Tests (Phase 2E)
# ----------------------------------------------------------------------

from src.experiment_v2 import evaluate_extended, run_experiment


def test_experiment_v2_isolated_run_and_artifacts(tmp_path):
    csv_path = tmp_path / "v2_small.csv"
    df, _, _ = generate_synthetic_dataset(rows=300, seed=42)
    df.to_csv(csv_path, index=False)
    splits_dir, _, _ = split_dataset(csv_path, output_dir=tmp_path / "splits", seed=42)

    exp_root = tmp_path / "experiments"
    run_dir, meta = run_experiment(splits_dir=splits_dir, output_root=exp_root, threshold_strategy="f1", seed=42)

    assert run_dir.parent == exp_root
    assert meta["experimental"] is True
    assert meta["deployed_to_production"] is False
    for fname in [
        "experimental_model.joblib",
        "experiment_metadata.json",
        "candidate_comparison.csv",
        "cross_validation.csv",
        "evaluation_report.json",
        "evaluation_report.md",
    ]:
        assert (run_dir / fname).exists(), f"Missing {fname}"

    required_metrics = {
        "accuracy", "precision", "recall", "f1", "mcc",
        "roc_auc", "average_precision", "brier_score", "log_loss", "confusion_matrix",
    }
    for split_name in ["train", "validation", "test"]:
        assert required_metrics <= set(meta["metrics"][split_name].keys())


def test_experiment_v2_defers_test_split_load_until_after_selection(tmp_path, monkeypatch):
    csv_path = tmp_path / "v2_small.csv"
    df, _, _ = generate_synthetic_dataset(rows=240, seed=11)
    df.to_csv(csv_path, index=False)
    splits_dir, _, _ = split_dataset(csv_path, output_dir=tmp_path / "splits", seed=11)

    events = []
    import src.experiment_v2 as exp_mod
    orig_load = exp_mod._load_single_split
    orig_thresh = exp_mod.choose_threshold

    def tracked_load(path):
        events.append(("load", path.name))
        return orig_load(path)

    def tracked_thresh(*args, **kwargs):
        events.append(("choose_threshold", None))
        return orig_thresh(*args, **kwargs)

    monkeypatch.setattr(exp_mod, "_load_single_split", tracked_load)
    monkeypatch.setattr(exp_mod, "choose_threshold", tracked_thresh)

    run_experiment(splits_dir=splits_dir, output_root=tmp_path / "exp", seed=11)
    test_load_idx = [i for i, e in enumerate(events) if e == ("load", "test_raw.csv")][0]
    last_thresh_idx = max(i for i, e in enumerate(events) if e[0] == "choose_threshold")
    assert test_load_idx > last_thresh_idx


def test_evaluate_extended_includes_mcc_and_log_loss():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    m = evaluate_extended(y, p, 0.5)
    assert m["mcc"] == pytest.approx(1.0)
    assert m["log_loss"] > 0.0


# ----------------------------------------------------------------------
# Explainability and Fairness Audit Tests (Phase 2F)
# ----------------------------------------------------------------------

from src.audit_v2 import compute_fairness_audit, run_audit


def test_audit_v2_outputs_and_artifact_isolation(tmp_path):
    csv_path = tmp_path / "v2_small.csv"
    df, _, _ = generate_synthetic_dataset(rows=240, seed=42)
    df.to_csv(csv_path, index=False)
    splits_dir, _, _ = split_dataset(csv_path, output_dir=tmp_path / "splits", seed=42)
    run_dir, _ = run_experiment(splits_dir=splits_dir, output_root=tmp_path / "exp", seed=42)

    model_sha_before = hashlib.sha256((run_dir / "experimental_model.joblib").read_bytes()).hexdigest()
    audit_dir = tmp_path / "audit"
    exp_r, fair_r = run_audit(
        experiment_dir=run_dir,
        validation_csv=splits_dir / "validation_raw.csv",
        audit_dir=audit_dir,
        min_group_size=10,
        seed=42,
    )
    model_sha_after = hashlib.sha256((run_dir / "experimental_model.joblib").read_bytes()).hexdigest()
    assert model_sha_before == model_sha_after

    for fname in [
        "explainability_report.json",
        "explainability_report.md",
        "fairness_report.json",
        "fairness_report.md",
        "feature_importance.png",
        "fairness_subgroups.png",
    ]:
        assert (audit_dir / fname).exists(), f"Missing {fname}"
    assert len(exp_r["permutation_importance"]) == 31
    assert "age_band" in fair_r["fairness"]["attributes"]
    assert "gender" in fair_r["fairness"]["attributes"]


def test_audit_v2_subgroup_min_group_size_and_missing():
    raw_df = pd.DataFrame({
        "age": [25] * 25 + [35] * 25 + [45] * 5,
        "gender": ["Male"] * 25 + ["Female"] * 22 + [np.nan] * 3 + ["Other"] * 5,
        "employment_type": ["Salaried"] * 55,
    })
    y_true = np.array(([0, 1] * 28)[:55])
    y_pred = np.array(([0, 1] * 28)[:55])

    res = compute_fairness_audit(raw_df, y_true, y_pred, min_group_size=20)
    gender_groups = {g["group"]: g for g in res["attributes"]["gender"]["groups"]}
    assert "Missing" in gender_groups
    assert gender_groups["Missing"]["count"] == 3
    assert gender_groups["Missing"]["meets_min_group_size"] is False
    assert gender_groups["Other"]["meets_min_group_size"] is False
    disp = res["attributes"]["gender"]["disparity_summary"]
    assert disp["eligible_groups"] == 2
    assert disp["reference_group_largest"] == "Male"
    assert "selection_rate_ci95" in gender_groups["Male"]
    lo, hi = gender_groups["Male"]["selection_rate_ci95"]
    assert 0.0 <= lo <= gender_groups["Male"]["selection_rate"] <= hi <= 1.0


def test_audit_v2_zero_denominator_safety():
    raw_df = pd.DataFrame({
        "gender": ["GroupA"] * 25 + ["GroupB"] * 25,
    })
    y_true = np.zeros(50, dtype=int)
    y_pred = np.zeros(50, dtype=int)

    res = compute_fairness_audit(raw_df, y_true, y_pred, min_group_size=20)
    for g in res["attributes"]["gender"]["groups"]:
        assert g["precision"] == 0.0
        assert g["recall"] == 0.0
        assert g["fpr"] == 0.0
        assert g["fnr"] == 0.0
        assert g["selection_rate"] == 0.0
    assert res["attributes"]["gender"]["disparity_summary"]["demographic_parity_ratio"] is None
