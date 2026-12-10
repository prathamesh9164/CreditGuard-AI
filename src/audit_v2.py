"""Isolated explainability and subgroup fairness audit for CreditGuard V2."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .preprocessing import RAW_FEATURES, TARGET, validate_inputs
except (ImportError, ValueError):
    from src.preprocessing import RAW_FEATURES, TARGET, validate_inputs

AUDIT_VERSION = "1.0.0"
MIN_GROUP_SIZE = 100
DEFAULT_EXPERIMENT_DIR = ROOT / "experiments" / "creditguard_v2" / "20261209T083303875620Z"
DEFAULT_VALIDATION_CSV = ROOT / "data" / "generated" / "creditguard_v2" / "splits" / "validation_raw.csv"
DEFAULT_AUDIT_DIR = ROOT / "experiments" / "creditguard_v2" / "audit"


def compute_permutation_importance_report(pipeline, x_val, y_val, n_repeats=5, sample_size=2000, seed=42):
    """Compute validation permutation importance on raw features."""
    n = min(int(sample_size), len(x_val))
    sample_x = x_val.sample(n=n, random_state=int(seed))
    sample_y = y_val.loc[sample_x.index]
    result = permutation_importance(
        pipeline,
        sample_x,
        sample_y,
        n_repeats=int(n_repeats),
        random_state=int(seed),
        scoring="average_precision",
        n_jobs=1,
    )
    rows = [
        {
            "feature": feat,
            "importance_mean": round(float(mean), 6),
            "importance_std": round(float(std), 6),
        }
        for feat, mean, std in zip(RAW_FEATURES, result.importances_mean, result.importances_std)
    ]
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    return rows


def compute_shap_explanations(pipeline, x_val, val_probs, seed=42, max_eval_rows=100, background_rows=40):
    """Compute end-to-end SHAP values over the full calibrated pipeline on validation data."""
    try:
        import shap
    except ImportError:
        return {"supported": False, "reason": "shap package is not installed.", "global_importance": [], "individual_examples": []}

    rng = np.random.default_rng(int(seed))
    bg_n = min(int(background_rows), len(x_val))
    eval_n = min(int(max_eval_rows), len(x_val))
    bg_df = x_val.sample(n=bg_n, random_state=int(seed))
    eval_df = x_val.sample(n=eval_n, random_state=int(seed) + 1)

    # Encode employment_type as integer codes for SHAP masker compatibility, then decode inside predict_fn
    emp_cats = sorted(x_val["employment_type"].dropna().unique().tolist())
    emp_to_idx = {c: i for i, c in enumerate(emp_cats)}

    def _to_numeric_matrix(df):
        out = df[RAW_FEATURES].copy()
        out["employment_type"] = out["employment_type"].map(lambda v: emp_to_idx.get(v, -1)).astype(float)
        return out.to_numpy(dtype=float)

    def _predict_from_matrix(arr):
        frame = pd.DataFrame(arr, columns=RAW_FEATURES)
        for col in RAW_FEATURES:
            if col == "employment_type":
                frame[col] = frame[col].map(
                    lambda v: emp_cats[int(round(v))] if np.isfinite(v) and 0 <= int(round(v)) < len(emp_cats) else np.nan
                )
            else:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return pipeline.predict_proba(frame)[:, 1]

    bg_mat = _to_numeric_matrix(bg_df)
    eval_mat = _to_numeric_matrix(eval_df)

    explainer = shap.PermutationExplainer(_predict_from_matrix, bg_mat, seed=int(seed))
    shap_exp = explainer(eval_mat, max_evals=2 * len(RAW_FEATURES) + 1, silent=True)
    shap_vals = np.asarray(shap_exp.values, dtype=float)
    mean_abs = np.abs(shap_vals).mean(axis=0)

    global_rows = [
        {"feature": feat, "mean_abs_shap": round(float(val), 6)}
        for feat, val in zip(RAW_FEATURES, mean_abs)
    ]
    global_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Individual explanations for 3 representative records (low, median, high predicted PD)
    order = np.argsort(val_probs)
    rep_indices = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    rep_labels = ["low_risk_representative", "median_risk_representative", "high_risk_representative"]
    rep_df = x_val.iloc[rep_indices]
    rep_mat = _to_numeric_matrix(rep_df)
    rep_exp = explainer(rep_mat, max_evals=2 * len(RAW_FEATURES) + 1, silent=True)
    rep_vals = np.asarray(rep_exp.values, dtype=float)
    base_val = float(np.mean(rep_exp.base_values))

    individuals = []
    for i, (label, row_idx) in enumerate(zip(rep_labels, rep_indices)):
        contrib = [
            {
                "feature": feat,
                "value": (None if pd.isna(x_val.iloc[row_idx][feat]) else (
                    str(x_val.iloc[row_idx][feat]) if feat == "employment_type" else round(float(x_val.iloc[row_idx][feat]), 4)
                )),
                "shap_value": round(float(rep_vals[i, j]), 6),
            }
            for j, feat in enumerate(RAW_FEATURES)
        ]
        contrib.sort(key=lambda r: abs(r["shap_value"]), reverse=True)
        individuals.append({
            "profile": label,
            "predicted_pd": round(float(val_probs[row_idx]), 6),
            "base_value": round(base_val, 6),
            "top_contributors": contrib[:6],
        })

    return {
        "supported": True,
        "method": "shap.PermutationExplainer (end-to-end calibrated pipeline)",
        "background_rows": bg_n,
        "evaluated_rows": eval_n,
        "global_importance": global_rows,
        "individual_examples": individuals,
        "_shap_values": shap_vals,
        "_eval_matrix": eval_mat,
    }


def _wilson_ci(successes, total, z=1.959963984540054):
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, float(center - half)), 6), round(min(1.0, float(center + half)), 6)]


def _subgroup_metrics_for_series(y_true, y_pred, group_series, min_group_size=MIN_GROUP_SIZE):
    """Compute fairness metrics and 95% Wilson CIs per subgroup, handling missing and small groups."""
    grouped_series = group_series.fillna("Missing").astype(str)
    groups = []
    for gname, idx in grouped_series.groupby(grouped_series).groups.items():
        mask = grouped_series.index.isin(idx)
        n = int(mask.sum())
        yt = y_true[mask]
        yp = y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        pos_true = int(tp + fn)
        pos_pred = int(tp + fp)
        neg_true = int(fp + tn)
        prevalence = float(yt.mean()) if n > 0 else 0.0
        sel_rate = float(yp.mean()) if n > 0 else 0.0
        precision = float(tp / pos_pred) if pos_pred > 0 else 0.0
        recall = float(tp / pos_true) if pos_true > 0 else 0.0
        fpr = float(fp / neg_true) if neg_true > 0 else 0.0
        fnr = float(fn / pos_true) if pos_true > 0 else 0.0
        accuracy = float((tp + tn) / n) if n > 0 else 0.0

        groups.append({
            "group": gname,
            "count": n,
            "meets_min_group_size": bool(n >= min_group_size),
            "default_prevalence": round(prevalence, 6),
            "default_prevalence_ci95": _wilson_ci(pos_true, n),
            "selection_rate": round(sel_rate, 6),
            "selection_rate_ci95": _wilson_ci(pos_pred, n),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "recall_ci95": _wilson_ci(int(tp), pos_true),
            "fpr": round(fpr, 6),
            "fpr_ci95": _wilson_ci(int(fp), neg_true),
            "fnr": round(fnr, 6),
            "accuracy": round(accuracy, 6),
        })

    groups.sort(key=lambda g: g["count"], reverse=True)
    eligible = [g for g in groups if g["meets_min_group_size"] and g["group"] != "Missing"]
    disparity = {}
    if len(eligible) >= 2:
        ref_group = eligible[0]  # Largest eligible group by sample size
        max_sel_g = max(eligible, key=lambda g: g["selection_rate"])
        min_sel_g = min(eligible, key=lambda g: g["selection_rate"])
        tprs = [g["recall"] for g in eligible]
        fprs = [g["fpr"] for g in eligible]
        max_sel, min_sel = max_sel_g["selection_rate"], min_sel_g["selection_rate"]
        disparity = {
            "reference_group_largest": ref_group["group"],
            "min_selection_group": min_sel_g["group"],
            "max_selection_group": max_sel_g["group"],
            "eligible_groups": len(eligible),
            "selection_rate_diff": round(max_sel - min_sel, 6),
            "demographic_parity_ratio": round(min_sel / max_sel, 6) if max_sel > 0 else None,
            "parity_ratio_definition": "min_selection_rate / max_selection_rate across eligible groups (n >= min_group_size, excluding Missing)",
            "tpr_diff": round(max(tprs) - min(tprs), 6),
            "fpr_diff": round(max(fprs) - min(fprs), 6),
        }

    return {"groups": groups, "disparity_summary": disparity}


def compute_fairness_audit(raw_df, y_true, y_pred, min_group_size=MIN_GROUP_SIZE):
    """Audit subgroup metrics across available demographic attributes without modifying model/threshold."""
    df = raw_df.copy()
    attributes = {}

    if "age" in df.columns:
        age_num = pd.to_numeric(df["age"], errors="coerce")
        age_bands = pd.cut(
            age_num,
            bins=[17, 29, 44, 59, 120],
            labels=["18-29", "30-44", "45-59", "60+"],
        ).astype("object")
        attributes["age_band"] = _subgroup_metrics_for_series(y_true, y_pred, age_bands, min_group_size)

    for col in ["gender", "employment_type", "education", "marital_status", "region"]:
        if col in df.columns:
            attributes[col] = _subgroup_metrics_for_series(y_true, y_pred, df[col], min_group_size)

    return {
        "min_group_size": int(min_group_size),
        "attributes": attributes,
    }


def _save_audit_plots(audit_dir, perm_rows, shap_res, fairness_res):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    saved = []

    # 1. Permutation importance plot
    top_perm = perm_rows[:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([r["feature"] for r in top_perm], [r["importance_mean"] for r in top_perm], color="#0f766e")
    ax.set_xlabel("Mean AP Drop (Validation Permutation Importance)")
    ax.set_title("CreditGuard V2 — Top 10 Features (Permutation Importance)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p1 = audit_dir / "feature_importance.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. SHAP summary plot
    if shap_res.get("supported") and shap_res.get("_shap_values") is not None:
        import shap
        fig = plt.figure(figsize=(7.5, 5))
        shap.summary_plot(
            shap_res["_shap_values"],
            shap_res["_eval_matrix"],
            feature_names=RAW_FEATURES,
            max_display=10,
            show=False,
        )
        plt.title("CreditGuard V2 — End-to-End SHAP Summary (Validation Sample)")
        plt.tight_layout()
        p2 = audit_dir / "shap_summary.png"
        plt.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2.name)

    # 3. Subgroup metric comparison plot (gender, age_band, employment_type)
    plot_attrs = [a for a in ["age_band", "gender", "employment_type"] if a in fairness_res["attributes"]]
    if plot_attrs:
        fig, axes = plt.subplots(1, len(plot_attrs), figsize=(5 * len(plot_attrs), 4.2), sharey=True)
        if len(plot_attrs) == 1:
            axes = [axes]
        for ax, attr in zip(axes, plot_attrs):
            eligible = [g for g in fairness_res["attributes"][attr]["groups"] if g["meets_min_group_size"]]
            labels = [g["group"] for g in eligible]
            x = np.arange(len(labels))
            w = 0.28
            ax.bar(x - w, [g["selection_rate"] for g in eligible], width=w, label="Selection Rate", color="#0f766e")
            ax.bar(x, [g["recall"] for g in eligible], width=w, label="Recall (TPR)", color="#2563eb")
            ax.bar(x + w, [g["fpr"] for g in eligible], width=w, label="FPR", color="#d97706")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
            ax.set_title(attr)
            ax.set_ylim(0, 1.0)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Rate")
        axes[-1].legend(loc="upper right", fontsize=8)
        fig.suptitle("CreditGuard V2 — Subgroup Fairness Metrics (Validation, Synthetic Data)")
        fig.tight_layout()
        p3 = audit_dir / "fairness_subgroups.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3.name)

    return saved


def _render_explainability_md(exp_report):
    lines = [
        "# CreditGuard V2 — Explainability Audit Report",
        "",
        f"- **Audit timestamp (UTC):** `{exp_report['created_at']}`",
        f"- **Dataset ID:** `{exp_report['dataset_id']}` (100% LLM-generated synthetic data)",
        f"- **Model artifact SHA-256:** `{exp_report['model_artifact_sha256']}`",
        f"- **Split manifest SHA-256:** `{exp_report['split_manifest_sha256']}`",
        f"- **Selected model:** `{exp_report['selected_model']}` (Feature Set `{exp_report['feature_set']}`, `T = {exp_report['selected_threshold']:.4f}`)",
        "",
        "> **Disclaimer:** Explanations describe statistical model dependence on synthetic validation data only. They do not establish causal effects or real-world credit-risk validity.",
        "",
        "## Top 10 Features — Validation Permutation Importance (AP Drop)",
        "",
        "| Rank | Feature | Mean Importance | Std |",
        "|---|---|---|---|",
    ]
    for i, r in enumerate(exp_report["permutation_importance"][:10], start=1):
        lines.append(f"| {i} | `{r['feature']}` | {r['importance_mean']:.6f} | {r['importance_std']:.6f} |")

    shap_info = exp_report["shap"]
    lines.extend(["", f"## SHAP Analysis (`{shap_info.get('method', 'unavailable')}`)", ""])
    if shap_info.get("supported"):
        lines.extend([
            f"- Evaluated on `{shap_info['evaluated_rows']}` validation rows (`{shap_info['background_rows']}` background rows).",
            "",
            "| Rank | Feature | Mean |SHAP| |",
            "|---|---|---|",
        ])
        for i, r in enumerate(shap_info["global_importance"][:10], start=1):
            lines.append(f"| {i} | `{r['feature']}` | {r['mean_abs_shap']:.6f} |")

        lines.extend(["", "## Representative Individual Explanations (Synthetic Records)", ""])
        for ex in shap_info["individual_examples"]:
            lines.append(f"### `{ex['profile']}` — Predicted PD: `{ex['predicted_pd']:.4f}` (Base: `{ex['base_value']:.4f}`)")
            for c in ex["top_contributors"]:
                lines.append(f"- `{c['feature']}` = `{c['value']}` → SHAP `{c['shap_value']:+.6f}`")
            lines.append("")
    else:
        lines.append(f"- SHAP unavailable: {shap_info.get('reason')}")

    return "\n".join(lines)


def _render_fairness_md(fair_report):
    lines = [
        "# CreditGuard V2 — Subgroup Fairness Audit Report",
        "",
        f"- **Audit timestamp (UTC):** `{fair_report['created_at']}`",
        f"- **Dataset ID:** `{fair_report['dataset_id']}` (100% LLM-generated synthetic data)",
        f"- **Model artifact SHA-256:** `{fair_report['model_artifact_sha256']}`",
        f"- **Split manifest SHA-256:** `{fair_report['split_manifest_sha256']}`",
        f"- **Selected threshold:** `{fair_report['selected_threshold']:.4f}` (unchanged)",
        f"- **Minimum group size for disparity ratios:** `{fair_report['fairness']['min_group_size']}`",
        "",
        "> **Disclaimer:** Demographic attributes (`age`, `gender`, `education`, `marital_status`, `region`) are audited only and are **not** model inputs (`employment_type` is the only categorical feature in `RAW_FEATURES`). Synthetic subgroup results do **not** establish real-world fairness or disparate-impact compliance.",
        "",
    ]

    for attr, info in fair_report["fairness"]["attributes"].items():
        lines.extend([
            f"## Attribute: `{attr}`",
            "",
            "| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ])
        for g in info["groups"]:
            sel_ci = g.get("selection_rate_ci95", [g["selection_rate"], g["selection_rate"]])
            rec_ci = g.get("recall_ci95", [g["recall"], g["recall"]])
            lines.append(
                f"| `{g['group']}` | {g['count']:,} | {g['meets_min_group_size']} | "
                f"{g['default_prevalence']:.2%} | {g['selection_rate']:.2%} ({sel_ci[0]:.1%}–{sel_ci[1]:.1%}) | "
                f"{g['precision']:.2%} | {g['recall']:.2%} ({rec_ci[0]:.1%}–{rec_ci[1]:.1%}) | "
                f"{g['fpr']:.2%} | {g['fnr']:.2%} | {g['accuracy']:.2%} |"
            )
        disp = info.get("disparity_summary") or {}
        if disp:
            lines.append(
                f"\n- **Disparity Summary (`n >= {fair_report['fairness']['min_group_size']}`, "
                f"largest ref: `{disp.get('reference_group_largest')}`, "
                f"min/max selection: `{disp.get('min_selection_group')}` / `{disp.get('max_selection_group')}`):** "
                f"Selection-rate diff = `{disp['selection_rate_diff']:.4f}`, "
                f"Parity ratio (`min/max`) = `{disp['demographic_parity_ratio']}`, "
                f"TPR diff = `{disp['tpr_diff']:.4f}`, FPR diff = `{disp['fpr_diff']:.4f}`.\n"
            )
        else:
            lines.append("\n- Fewer than 2 eligible groups meeting minimum size threshold.\n")

    return "\n".join(lines)


def run_audit(
    experiment_dir=DEFAULT_EXPERIMENT_DIR,
    validation_csv=DEFAULT_VALIDATION_CSV,
    audit_dir=DEFAULT_AUDIT_DIR,
    min_group_size=MIN_GROUP_SIZE,
    seed=42,
):
    """Run read-only explainability and fairness audit on the V2 experimental model."""
    experiment_dir = Path(experiment_dir)
    validation_csv = Path(validation_csv)
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    model_path = experiment_dir / "experimental_model.joblib"
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    meta = artifact["metadata"]
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    raw_df = pd.read_csv(validation_csv)
    x_val = validate_inputs(raw_df)
    y_val = raw_df[TARGET].astype(int).to_numpy()
    threshold = float(meta["selected_threshold"])
    val_probs = pipeline.predict_proba(x_val)[:, 1]
    y_pred = (val_probs >= threshold).astype(int)

    perm_rows = compute_permutation_importance_report(
        pipeline, x_val, raw_df[TARGET].astype(int), n_repeats=5, sample_size=2000, seed=seed
    )
    shap_res = compute_shap_explanations(pipeline, x_val, val_probs, seed=seed)
    fairness_res = compute_fairness_audit(raw_df, y_val, y_pred, min_group_size=min_group_size)
    plots = _save_audit_plots(audit_dir, perm_rows, shap_res, fairness_res)

    shap_serializable = {k: v for k, v in shap_res.items() if not k.startswith("_")}
    created_at = datetime.now(timezone.utc).isoformat()
    val_sha = hashlib.sha256(validation_csv.read_bytes()).hexdigest()
    try:
        import shap as _shap
        shap_ver = _shap.__version__
    except ImportError:
        shap_ver = None
    common = {
        "audit_version": AUDIT_VERSION,
        "created_at": created_at,
        "dataset_id": meta.get("dataset_id", "creditguard_v2"),
        "experiment_run_id": meta.get("run_id"),
        "model_artifact_sha256": model_sha,
        "split_manifest_sha256": meta.get("split_manifest_sha256"),
        "validation_csv_sha256": val_sha,
        "selected_model": meta.get("selected_model"),
        "feature_set": meta.get("feature_set"),
        "selected_threshold": threshold,
        "validation_rows": int(len(raw_df)),
        "plots": plots,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "shap": shap_ver,
        },
    }

    exp_report = {**common, "permutation_importance": perm_rows, "shap": shap_serializable}
    fair_report = {**common, "fairness": fairness_res}

    (audit_dir / "explainability_report.json").write_text(json.dumps(exp_report, indent=2), encoding="utf-8")
    (audit_dir / "explainability_report.md").write_text(_render_explainability_md(exp_report), encoding="utf-8")
    (audit_dir / "fairness_report.json").write_text(json.dumps(fair_report, indent=2), encoding="utf-8")
    (audit_dir / "fairness_report.md").write_text(_render_fairness_md(fair_report), encoding="utf-8")
    return exp_report, fair_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--validation-csv", type=Path, default=DEFAULT_VALIDATION_CSV)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--min-group-size", type=int, default=MIN_GROUP_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exp_r, fair_r = run_audit(
        experiment_dir=args.experiment_dir,
        validation_csv=args.validation_csv,
        audit_dir=args.audit_dir,
        min_group_size=args.min_group_size,
        seed=args.seed,
    )
    print(json.dumps({
        "audit_dir": str(args.audit_dir),
        "top_feature_perm": exp_r["permutation_importance"][0],
        "shap_supported": exp_r["shap"]["supported"],
        "audited_attributes": list(fair_r["fairness"]["attributes"].keys()),
        "plots": exp_r["plots"],
    }, indent=2))
