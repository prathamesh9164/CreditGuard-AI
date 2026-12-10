"""Standalone synthetic-data quality and split-integrity validator for CreditGuard AI."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .preprocessing import (
        BILLS,
        COUNT_FEATURES,
        DELAYS,
        EMPLOYMENT_TYPES,
        NUMERIC_FEATURES,
        PAYMENTS,
        RAW_FEATURES,
        TARGET,
    )
except (ImportError, ValueError):
    from src.preprocessing import (
        BILLS,
        COUNT_FEATURES,
        DELAYS,
        EMPLOYMENT_TYPES,
        NUMERIC_FEATURES,
        PAYMENTS,
        RAW_FEATURES,
        TARGET,
    )

VALIDATOR_VERSION = "1.0.0"
ID_COLUMN = "customer_id"
SUPPLEMENTARY_RAW_COLUMNS = [
    "age",
    "gender",
    "education",
    "marital_status",
    "region",
    "employment_years",
    "account_tenure_months",
    "collections_history",
    "minimum_payment_ratio",
]
SUPPLEMENTARY_NUMERIC = [
    "age",
    "employment_years",
    "account_tenure_months",
    "collections_history",
    "minimum_payment_ratio",
]
SUPPLEMENTARY_COUNTS = ["age", "account_tenure_months", "collections_history"]
REQUIRED_COLUMNS = [ID_COLUMN] + RAW_FEATURES + [TARGET]
ALL_RAW_COLUMNS = [ID_COLUMN] + RAW_FEATURES + SUPPLEMENTARY_RAW_COLUMNS + [TARGET]

SEVERITY_RANK = {"PASS": 0, "WARNING": 1, "FAIL": 2}


def _worst_status(statuses):
    if not statuses:
        return "PASS"
    return max(statuses, key=lambda s: SEVERITY_RANK.get(s, 0))


def _make_check(name, status, summary, details=None):
    return {
        "name": name,
        "status": status,
        "summary": summary,
        "details": details or {},
    }


def _check_schema(df):
    cols = list(df.columns)
    col_set = set(cols)
    missing = sorted(set(REQUIRED_COLUMNS) - col_set)
    extra = sorted(col_set - set(REQUIRED_COLUMNS))
    supplementary_present = [c for c in extra if c in SUPPLEMENTARY_RAW_COLUMNS]
    other_extra = [c for c in extra if c not in SUPPLEMENTARY_RAW_COLUMNS]

    dup_cols = df.columns[df.columns.duplicated()].tolist()
    if df.empty or missing or dup_cols:
        status = "FAIL"
        summary = (
            f"Missing required columns: {missing}" if missing
            else ("Duplicate columns found" if dup_cols else "Dataset is empty")
        )
    elif other_extra:
        status = "WARNING"
        summary = f"All required columns present; {len(supplementary_present)} supplementary and {len(other_extra)} extra columns found."
    else:
        status = "PASS"
        summary = f"All {len(REQUIRED_COLUMNS)} required columns present ({len(supplementary_present)} supplementary raw columns)."

    return _make_check(
        "schema_and_types",
        status,
        summary,
        {
            "rows": int(len(df)),
            "columns": int(len(cols)),
            "missing_required": missing,
            "duplicate_columns": dup_cols,
            "supplementary_present": supplementary_present,
            "other_extra_columns": other_extra,
            "dtypes": {c: str(df[c].dtype) for c in cols},
        },
    )


def _check_target(df):
    if TARGET not in df.columns:
        return _make_check("target_validity", "FAIL", f"Target column '{TARGET}' is missing.")
    s = df[TARGET]
    nulls = int(s.isna().sum())
    non_null = s.dropna()
    valid_binary = bool(non_null.isin([0, 1]).all()) and non_null.nunique() == 2
    if nulls > 0 or not valid_binary:
        return _make_check(
            "target_validity",
            "FAIL",
            f"Invalid target values (nulls={nulls}, unique={non_null.unique().tolist()[:10]}).",
            {"nulls": nulls, "unique_values": non_null.unique().tolist()[:10]},
        )
    counts = {str(int(k)): int(v) for k, v in non_null.value_counts().to_dict().items()}
    prevalence = float(non_null.mean())
    status = "PASS" if 0.05 <= prevalence <= 0.40 else "WARNING"
    return _make_check(
        "target_validity",
        status,
        f"Binary target valid; default prevalence = {prevalence:.2%} ({counts.get('1', 0):,} / {len(df):,}).",
        {"counts": counts, "default_prevalence": prevalence, "nulls": nulls},
    )


def _check_missingness_and_duplicates(df, warn_null_pct=0.05):
    null_counts = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    null_pcts = {c: round(float(v / max(len(df), 1)), 4) for c, v in null_counts.items()}
    high_null_cols = {c: p for c, p in null_pcts.items() if p > warn_null_pct}

    exact_dups = int(df.duplicated().sum())
    dup_ids = int(df[ID_COLUMN].duplicated().sum()) if ID_COLUMN in df.columns else 0
    null_ids = int(df[ID_COLUMN].isna().sum()) if ID_COLUMN in df.columns else 0

    if null_ids > 0:
        status = "FAIL"
        summary = f"{null_ids} missing {ID_COLUMN} values."
    elif exact_dups > 0 or dup_ids > 0 or high_null_cols:
        status = "WARNING"
        summary = (
            f"exact_duplicates={exact_dups}, duplicate_ids={dup_ids}, "
            f"columns_with_nulls={len(null_counts)}."
        )
    elif null_counts:
        status = "WARNING"
        summary = f"{len(null_counts)} columns contain missing values (all <= {warn_null_pct:.1%})."
    else:
        status = "PASS"
        summary = "No missing values, exact duplicates, or duplicate customer IDs."

    return _make_check(
        "missingness_and_duplicates",
        status,
        summary,
        {
            "null_counts": null_counts,
            "null_percentages": null_pcts,
            "exact_duplicate_rows": exact_dups,
            "duplicate_customer_ids": dup_ids,
            "null_customer_ids": null_ids,
        },
    )


def _check_ranges_and_domains(df):
    non_neg_cols = [c for c in NUMERIC_FEATURES + SUPPLEMENTARY_NUMERIC if c in df.columns]
    count_cols = [c for c in COUNT_FEATURES + SUPPLEMENTARY_COUNTS if c in df.columns]

    negative_counts = {}
    non_numeric_errors = {}
    infinity_counts = {}
    fractional_counts = {}

    for col in non_neg_cols:
        orig = df[col]
        num = pd.to_numeric(orig, errors="coerce")
        bad_parse = int((orig.notna() & num.isna()).sum())
        if bad_parse:
            non_numeric_errors[col] = bad_parse
        inf_cnt = int(np.isinf(num.dropna().to_numpy(dtype=float)).sum())
        if inf_cnt:
            infinity_counts[col] = inf_cnt
        neg_cnt = int((num.dropna() < 0).sum())
        if neg_cnt:
            negative_counts[col] = neg_cnt
        if col in count_cols:
            frac_cnt = int((num.dropna() % 1 != 0).sum())
            if frac_cnt:
                fractional_counts[col] = frac_cnt

    invalid_employment = {}
    if "employment_type" in df.columns:
        emp = df["employment_type"].dropna().astype(str)
        bad_emp = emp[~emp.isin(EMPLOYMENT_TYPES)]
        if not bad_emp.empty:
            invalid_employment = {str(k): int(v) for k, v in bad_emp.value_counts().to_dict().items()}

    dirty_categories = {}
    for col in ["gender", "education", "marital_status", "employment_type", "region"]:
        if col in df.columns:
            vals = df[col].dropna().astype(str)
            ws_issues = int((vals != vals.str.strip()).sum())
            if ws_issues:
                dirty_categories[col] = ws_issues

    underage = int((pd.to_numeric(df["age"], errors="coerce") < 18).sum()) if "age" in df.columns else 0
    over_limit_1_to_2 = 0
    extreme_util_gt_2 = 0
    if "credit_utilization" in df.columns:
        util = pd.to_numeric(df["credit_utilization"], errors="coerce").dropna()
        over_limit_1_to_2 = int(((util > 1.0) & (util <= 2.0)).sum())
        extreme_util_gt_2 = int((util > 2.0).sum())

    if negative_counts or non_numeric_errors or infinity_counts or fractional_counts or invalid_employment:
        status = "FAIL" if (negative_counts or non_numeric_errors or infinity_counts or fractional_counts) else "WARNING"
    elif dirty_categories or underage > 0 or extreme_util_gt_2 > 0:
        status = "WARNING"
    else:
        status = "PASS"

    summary = (
        f"negatives={len(negative_counts)}, fractional_counts={len(fractional_counts)}, "
        f"invalid_employment={sum(invalid_employment.values())}, underage(<18)={underage}, "
        f"over_limit(1-2)={over_limit_1_to_2}, extreme_util(>2)={extreme_util_gt_2}."
    )
    return _make_check(
        "ranges_and_domains",
        status,
        summary,
        {
            "negative_value_columns": negative_counts,
            "non_numeric_columns": non_numeric_errors,
            "infinity_columns": infinity_counts,
            "fractional_count_columns": fractional_counts,
            "invalid_employment_types": invalid_employment,
            "whitespace_dirty_categories": dirty_categories,
            "underage_lt_18": underage,
            "over_limit_utilization_1_to_2": over_limit_1_to_2,
            "extreme_utilization_gt_2": extreme_util_gt_2,
        },
    )


def _check_logical_consistency(df):
    findings = {}

    if {"credit_utilization", "current_outstanding", "credit_limit"} <= set(df.columns):
        util = pd.to_numeric(df["credit_utilization"], errors="coerce")
        out = pd.to_numeric(df["current_outstanding"], errors="coerce")
        lim = pd.to_numeric(df["credit_limit"], errors="coerce")
        valid = util.notna() & out.notna() & lim.gt(0)
        diff = (util[valid] - (out[valid] / lim[valid])).abs()
        findings["utilization_vs_balance_limit_mismatch_gt_0_05"] = int((diff > 0.05).sum())
        findings["outstanding_gt_credit_limit"] = int((out[valid] > lim[valid]).sum())

    if {"employment_years", "age"} <= set(df.columns):
        emp_y = pd.to_numeric(df["employment_years"], errors="coerce")
        age = pd.to_numeric(df["age"], errors="coerce")
        valid = emp_y.notna() & age.notna()
        findings["employment_years_gt_age_minus_14"] = int((emp_y[valid] > (age[valid] - 14)).sum())

    if {"employment_type", "employment_years"} <= set(df.columns):
        emp_y = pd.to_numeric(df["employment_years"], errors="coerce")
        unemp = df["employment_type"].astype(str).str.strip().eq("Unemployed")
        findings["unemployed_with_positive_employment_years"] = int((unemp & emp_y.gt(0)).sum())

    if {"cash_advance_6m", "credit_limit"} <= set(df.columns):
        cash = pd.to_numeric(df["cash_advance_6m"], errors="coerce")
        lim = pd.to_numeric(df["credit_limit"], errors="coerce")
        findings["cash_advance_gt_credit_limit"] = int((cash > lim).sum())

    if set(DELAYS + ["missed_payment_count_12m"]) <= set(df.columns):
        delayed_6m = df[DELAYS].apply(pd.to_numeric, errors="coerce").gt(0).sum(axis=1)
        missed_12m = pd.to_numeric(df["missed_payment_count_12m"], errors="coerce")
        findings["delayed_months_6m_gt_missed_12m"] = int((delayed_6m > missed_12m).sum())

    if set(BILLS + PAYMENTS) <= set(df.columns):
        tot_bill = df[BILLS].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        tot_pay = df[PAYMENTS].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        findings["zero_bill_with_positive_payment"] = int(((tot_bill == 0) & (tot_pay > 0)).sum())

    total_issues = sum(findings.values())
    status = "WARNING" if total_issues > 0 else "PASS"
    summary = (
        f"{total_issues:,} logical consistency diagnostic flags across {len(findings)} checks."
        if total_issues > 0
        else "All checked logical consistency invariants hold."
    )
    return _make_check("logical_consistency", status, summary, findings)


def _check_target_and_feature_diagnostics(df, dominance_auc_threshold=0.75):
    if TARGET not in df.columns or df[TARGET].dropna().nunique() != 2:
        return _make_check("target_feature_diagnostics", "FAIL", "Cannot compute target diagnostics without valid binary target.")

    y = df[TARGET].astype(int)
    num_cols = [c for c in RAW_FEATURES + SUPPLEMENTARY_NUMERIC if c in df.columns and c != "employment_type"]
    diagnostics = []
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.dropna().nunique() < 2:
            continue
        filled = s.fillna(s.median())
        pearson = float(filled.corr(y, method="pearson"))
        spearman = float(filled.corr(y, method="spearman"))
        auc = float(roc_auc_score(y, filled))
        auc_sym = max(auc, 1.0 - auc)
        diagnostics.append({
            "feature": col,
            "pearson_r": round(pearson, 4),
            "spearman_r": round(spearman, 4),
            "single_feature_roc_auc": round(auc_sym, 4),
        })

    diagnostics.sort(key=lambda r: r["single_feature_roc_auc"], reverse=True)
    dominant = [d for d in diagnostics if d["single_feature_roc_auc"] >= dominance_auc_threshold]
    status = "WARNING" if dominant else "PASS"
    summary = (
        f"Synthetic-data diagnostic: {len(dominant)} feature(s) exceed single-feature ROC-AUC {dominance_auc_threshold:.2f}: "
        + ", ".join(f"{d['feature']} ({d['single_feature_roc_auc']:.4f})" for d in dominant)
        if dominant
        else f"Synthetic-data diagnostic: max single-feature ROC-AUC is {diagnostics[0]['single_feature_roc_auc']:.4f} (< {dominance_auc_threshold:.2f})."
    )
    return _make_check(
        "target_feature_diagnostics",
        status,
        summary,
        {
            "note": "Synthetic-data diagnostics only; not evidence of real-world credit-risk performance.",
            "dominance_auc_threshold": dominance_auc_threshold,
            "dominant_features": dominant,
            "top_10_features": diagnostics[:10],
        },
    )


def validate_dataset(df, dataset_label="dataset", dominance_auc_threshold=0.75):
    """Run all dataset-level validation checks and return a structured report dict."""
    checks = [
        _check_schema(df),
        _check_target(df),
        _check_missingness_and_duplicates(df),
        _check_ranges_and_domains(df),
        _check_logical_consistency(df),
        _check_target_and_feature_diagnostics(df, dominance_auc_threshold=dominance_auc_threshold),
    ]
    overall = _worst_status([c["status"] for c in checks])
    return {
        "dataset": dataset_label,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "overall_status": overall,
        "checks": checks,
    }


def validate_splits(split_frames):
    """Verify partition integrity (zero ID overlap, consistent schemas, descriptive stats only)."""
    names = list(split_frames.keys())
    id_sets = {}
    dup_ids_within = {}
    target_rates = {}
    schemas = {}

    for name, df in split_frames.items():
        schemas[name] = list(df.columns)
        if ID_COLUMN in df.columns:
            dup_ids_within[name] = int(df[ID_COLUMN].duplicated().sum())
            id_sets[name] = set(df[ID_COLUMN].dropna())
        if TARGET in df.columns and df[TARGET].notna().all():
            target_rates[name] = round(float(df[TARGET].mean()), 6)

    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a in id_sets and b in id_sets:
                shared = len(id_sets[a] & id_sets[b])
                if shared > 0:
                    overlaps[f"{a}__{b}"] = shared

    schema_consistent = len({tuple(cols) for cols in schemas.values()}) == 1

    # Descriptive distribution check on numeric RAW_FEATURES (train vs val/test mean z-shift)
    large_shifts = []
    if "train" in split_frames:
        train_df = split_frames["train"]
        for other_name in [n for n in names if n != "train"]:
            other_df = split_frames[other_name]
            for col in [c for c in NUMERIC_FEATURES if c in train_df.columns and c in other_df.columns]:
                tr_s = pd.to_numeric(train_df[col], errors="coerce").dropna()
                ot_s = pd.to_numeric(other_df[col], errors="coerce").dropna()
                if len(tr_s) > 0 and len(ot_s) > 0 and tr_s.std() > 0:
                    z_shift = abs(float(ot_s.mean() - tr_s.mean())) / float(tr_s.std())
                    if z_shift > 0.10:
                        large_shifts.append({"split": other_name, "feature": col, "mean_z_shift": round(z_shift, 4)})

    if overlaps or any(v > 0 for v in dup_ids_within.values()) or not schema_consistent:
        status = "FAIL"
    elif large_shifts:
        status = "WARNING"
    else:
        status = "PASS"

    summary = (
        f"ID overlaps={len(overlaps)}, schema_consistent={schema_consistent}, "
        f"target_rates={target_rates}, large_mean_shifts={len(large_shifts)}."
    )
    return _make_check(
        "split_integrity",
        status,
        summary,
        {
            "note": "Descriptive split integrity check only; holdout test metrics are never used for model/threshold selection.",
            "rows_per_split": {n: int(len(df)) for n, df in split_frames.items()},
            "duplicate_ids_within_split": dup_ids_within,
            "cross_split_id_overlaps": overlaps,
            "schema_consistent": schema_consistent,
            "target_prevalence_per_split": target_rates,
            "large_mean_shifts_gt_0_10_std": large_shifts,
        },
    )


def render_markdown_report(report):
    """Render a human-readable Markdown summary from the validation JSON dict."""
    lines = [
        "# CreditGuard AI — Synthetic Data Quality Report",
        "",
        f"- **Generated at (UTC):** `{report['generated_at']}`",
        f"- **Validator version:** `{report['validator_version']}`",
        f"- **Overall status:** **{report['overall_status']}**",
        "",
        "> **Note:** All diagnostics below evaluate synthetic LLM-generated data and do not establish real-world credit-risk performance.",
        "",
    ]

    for ds in report["datasets"]:
        lines.extend([
            f"## Dataset: `{ds['dataset']}`",
            f"- **Rows:** {ds['rows']:,} | **Columns:** {ds['columns']} | **Status:** **{ds['overall_status']}**",
            "",
            "| Check | Status | Summary |",
            "|---|---|---|",
        ])
        for chk in ds["checks"]:
            lines.append(f"| `{chk['name']}` | **{chk['status']}** | {chk['summary']} |")
        lines.append("")

        # Highlight key logical & dominance findings if present
        for chk in ds["checks"]:
            if chk["name"] == "logical_consistency" and chk["status"] != "PASS":
                lines.append("### Logical Consistency Findings")
                for k, v in chk["details"].items():
                    if v > 0:
                        lines.append(f"- `{k}`: **{v:,}** rows")
                lines.append("")
            if chk["name"] == "target_feature_diagnostics" and chk["details"].get("dominant_features"):
                lines.append("### Dominant Individual Features (Synthetic Diagnostic)")
                for d in chk["details"]["dominant_features"]:
                    lines.append(
                        f"- `{d['feature']}`: single-feature ROC-AUC = **{d['single_feature_roc_auc']:.4f}** "
                        f"(Pearson r = `{d['pearson_r']:+.4f}`, Spearman r = `{d['spearman_r']:+.4f}`)"
                    )
                lines.append("")

    if report.get("split_integrity"):
        si = report["split_integrity"]
        lines.extend([
            "## Split Integrity",
            f"- **Status:** **{si['status']}** — {si['summary']}",
            f"- **Rows per split:** {si['details']['rows_per_split']}",
            f"- **Target prevalence per split:** {si['details']['target_prevalence_per_split']}",
            f"- **Cross-split ID overlaps:** {si['details']['cross_split_id_overlaps'] or 'None'}",
            "",
        ])

    return "\n".join(lines)


def _display_path(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def run_validation(input_path, splits_dir=None, output_dir=ROOT / "reports"):
    """Validate an input CSV and optional splits directory, writing JSON and MD reports."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    datasets = [validate_dataset(df, dataset_label=_display_path(input_path))]

    split_integrity = None
    if splits_dir is not None and Path(splits_dir).exists():
        split_frames = {}
        for name in ["train", "validation", "test"]:
            sp = Path(splits_dir) / f"{name}_raw.csv"
            if sp.exists():
                sdf = pd.read_csv(sp)
                split_frames[name] = sdf
                datasets.append(validate_dataset(sdf, dataset_label=_display_path(sp)))
        if split_frames:
            split_integrity = validate_splits(split_frames)

    all_statuses = [d["overall_status"] for d in datasets]
    if split_integrity is not None:
        all_statuses.append(split_integrity["status"])

    report = {
        "validator_version": VALIDATOR_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": _worst_status(all_statuses),
        "datasets": datasets,
        "split_integrity": split_integrity,
    }

    (output_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output_dir / "data_quality_report.md").write_text(
        render_markdown_report(report), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "raw" / "creditguard_synthetic_credit_risk_100k.csv",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "splits",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports",
    )
    args = parser.parse_args()
    result = run_validation(args.input, args.splits_dir, args.output_dir)
    print(json.dumps({"overall_status": result["overall_status"], "datasets": len(result["datasets"])}, indent=2))
