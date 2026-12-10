"""Isolated experimental training and evaluation pipeline for creditguard_v2."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import lightgbm
except ImportError:
    lightgbm = None

try:
    from .evaluation import choose_threshold, evaluate
    from .preprocessing import FEATURES_A, FEATURES_B, RAW_FEATURES, TARGET, validate_inputs
    from .train import candidates, tuning_grid
except (ImportError, ValueError):
    from src.evaluation import choose_threshold, evaluate
    from src.preprocessing import FEATURES_A, FEATURES_B, RAW_FEATURES, TARGET, validate_inputs
    from src.train import candidates, tuning_grid

EXPERIMENT_VERSION = "1.0.0"
DEFAULT_SPLITS_DIR = ROOT / "data" / "generated" / "creditguard_v2" / "splits"
DEFAULT_OUTPUT_ROOT = ROOT / "experiments" / "creditguard_v2"


def _load_single_split(split_path):
    df = pd.read_csv(split_path)
    if TARGET not in df or not df[TARGET].isin([0, 1]).all() or df[TARGET].nunique() != 2:
        raise ValueError(f"{split_path.name}: target must contain both binary classes without nulls.")
    if "customer_id" not in df or df["customer_id"].isna().any() or df["customer_id"].duplicated().any():
        raise ValueError(f"{split_path.name}: each record needs a unique customer_id.")
    return validate_inputs(df), df[TARGET].astype(int), set(df["customer_id"])


def evaluate_extended(y, probabilities, threshold):
    """Compute standard metrics plus MCC and log_loss."""
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-15, 1.0 - 1e-15)
    preds = (probs >= threshold).astype(int)
    base = evaluate(y, probs, threshold)
    base["mcc"] = float(matthews_corrcoef(y, preds))
    base["log_loss"] = float(log_loss(y, probs, labels=[0, 1]))
    return base


def _save_plots(run_dir, y_test, test_prob, val_thresholds, selected_threshold):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    saved = []
    obs, pred = calibration_curve(y_test, test_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Ideal calibration")
    ax.plot(pred, obs, "o-", color="#0f766e", label="Experimental model")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Default Rate")
    ax.set_title("Holdout Test Calibration Curve (creditguard_v2)")
    ax.legend()
    ax.grid(alpha=0.25)
    cal_path = run_dir / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(cal_path, dpi=150)
    plt.close(fig)
    saved.append(cal_path.name)

    t_df = pd.DataFrame(val_thresholds)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for col, color in [("accuracy", "#0f766e"), ("precision", "#2563eb"), ("recall", "#d97706"), ("f1", "#dc2626")]:
        ax.plot(t_df["threshold"], t_df[col], label=col.upper(), color=color)
    ax.axvline(selected_threshold, linestyle="--", color="#0f172a", label=f"Selected T={selected_threshold:.3f}")
    ax.set_xlabel("Decision Probability Threshold")
    ax.set_ylabel("Validation Score")
    ax.set_title("Validation Threshold Trade-Off (creditguard_v2)")
    ax.legend()
    ax.grid(alpha=0.25)
    thr_path = run_dir / "threshold_tradeoff.png"
    fig.tight_layout()
    fig.savefig(thr_path, dpi=150)
    plt.close(fig)
    saved.append(thr_path.name)
    return saved


def _render_evaluation_markdown(report):
    tr = report["metrics"]["train"]
    va = report["metrics"]["validation"]
    te = report["metrics"]["test"]
    ref = report.get("production_champion_reference")

    lines = [
        "# CreditGuard V2 — Experimental Training & Evaluation Report",
        "",
        f"- **Run ID:** `{report['run_id']}` (Experimental — NOT deployed to production)",
        f"- **Generated at (UTC):** `{report['created_at']}`",
        f"- **Dataset ID:** `{report['dataset_id']}` (100% synthetic LLM-pipeline data)",
        f"- **Selected Model:** `{report['selected_model']}` (Feature Set `{report['feature_set']}`, `{len(report['selected_features'])}` features)",
        f"- **Calibration:** `{report['calibration_method']}`",
        f"- **Selected Threshold (`{report['threshold_strategy']}` on validation):** `{report['selected_threshold']:.4f}`",
        "",
        "## Partition Summary",
        "",
        "| Split | Rows | Default Prevalence |",
        "|---|---|---|",
        f"| Train | {tr['rows']:,} | {tr['default_rate']:.4%} |",
        f"| Validation | {va['rows']:,} | {va['default_rate']:.4%} |",
        f"| Holdout Test | {te['rows']:,} | {te['default_rate']:.4%} |",
        "",
        "## Evaluation Metrics (Locked Model & Threshold)",
        "",
        "| Metric | Train | Validation | Holdout Test |",
        "|---|---|---|---|",
        f"| Accuracy | {tr['accuracy']:.4%} | {va['accuracy']:.4%} | **{te['accuracy']:.4%}** |",
        f"| Precision | {tr['precision']:.4%} | {va['precision']:.4%} | **{te['precision']:.4%}** |",
        f"| Recall | {tr['recall']:.4%} | {va['recall']:.4%} | **{te['recall']:.4%}** |",
        f"| F1 Score | {tr['f1']:.4f} | {va['f1']:.4f} | **{te['f1']:.4f}** |",
        f"| MCC | {tr['mcc']:.4f} | {va['mcc']:.4f} | **{te['mcc']:.4f}** |",
        f"| ROC-AUC | {tr['roc_auc']:.4f} | {va['roc_auc']:.4f} | **{te['roc_auc']:.4f}** |",
        f"| Average Precision | {tr['average_precision']:.4f} | {va['average_precision']:.4f} | **{te['average_precision']:.4f}** |",
        f"| Brier Score | {tr['brier_score']:.4f} | {va['brier_score']:.4f} | **{te['brier_score']:.4f}** |",
        f"| Log Loss | {tr['log_loss']:.4f} | {va['log_loss']:.4f} | **{te['log_loss']:.4f}** |",
        "",
        f"- **Holdout Test Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `{te['confusion_matrix']}`",
        "",
    ]

    if ref:
        lines.extend([
            "## Production Champion Reference (Different Underlying Dataset)",
            "",
            f"- **Production Model:** `{ref['model_name']}` (Feature Set `{ref['feature_set']}`, `T = {ref['threshold']:.2f}`)",
            f"- **Production Test Metrics (V1 Dataset):** Accuracy `{ref['test']['accuracy']:.2%}`, ROC-AUC `{ref['test']['roc_auc']:.4f}`, AP `{ref['test']['average_precision']:.4f}`, Brier `{ref['test']['brier_score']:.4f}`.",
            "- **Caveat:** The production champion was trained on the older dataset where `missed_payment_count_12m` alone accounted for ~0.784 single-feature ROC-AUC. Direct metric differences do **not** establish a fair model improvement.",
            "",
        ])

    return "\n".join(lines)


def run_experiment(
    splits_dir=DEFAULT_SPLITS_DIR,
    output_root=DEFAULT_OUTPUT_ROOT,
    threshold_strategy="f1",
    seed=42,
    production_metadata_path=ROOT / "models" / "model_metadata.json",
):
    """Run isolated training, validation selection, and one-time holdout test evaluation."""
    splits_dir = Path(splits_dir)
    output_root = Path(output_root)

    # Phase 1: Load ONLY train and validation splits during model, calibration & threshold selection.
    x_train, y_train, train_ids = _load_single_split(splits_dir / "train_raw.csv")
    x_val, y_val, val_ids = _load_single_split(splits_dir / "validation_raw.csv")
    if train_ids & val_ids:
        raise ValueError("Customer IDs overlap between train and validation splits.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    leaderboard, candidates_by_key = [], {}
    for family, feature_set, model in candidates():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        val_m = evaluate_extended(y_val, model.predict_proba(x_val)[:, 1], 0.50)
        train_m = evaluate_extended(y_train, model.predict_proba(x_train)[:, 1], 0.50)
        leaderboard.append({
            "model": family,
            "feature_set": feature_set,
            **{k: v for k, v in val_m.items() if k != "confusion_matrix"},
            "train_average_precision": train_m["average_precision"],
            "ap_gap": train_m["average_precision"] - val_m["average_precision"],
            "fit_seconds": round(time.perf_counter() - started, 3),
        })
        candidates_by_key[(family, feature_set)] = (val_m["average_precision"], model)

    leaderboard_df = pd.DataFrame(leaderboard).sort_values("average_precision", ascending=False).reset_index(drop=True)
    leaderboard_df.to_csv(run_dir / "candidate_comparison.csv", index=False)

    # Tune top 3 candidates via 3-fold StratifiedKFold on training data only
    top_keys = list(zip(leaderboard_df["model"], leaderboard_df["feature_set"]))[:3]
    best_key = top_keys[0]
    best_val_ap, champion = candidates_by_key[best_key]
    family, feature_set = best_key
    tuned_selected = False
    best_cv_params, best_cv_score = {}, float(best_val_ap)
    cv_frames = []

    for cand_family, cand_features in top_keys:
        _, cand_model = candidates_by_key[(cand_family, cand_features)]
        search = GridSearchCV(
            clone(cand_model),
            tuning_grid(cand_family),
            scoring="average_precision",
            cv=StratifiedKFold(3, shuffle=True, random_state=int(seed)),
            n_jobs=1,
            refit=True,
        )
        search.fit(x_train, y_train)
        cv_df = pd.DataFrame(search.cv_results_)
        cv_df.insert(0, "feature_set", cand_features)
        cv_df.insert(0, "model", cand_family)
        tuned_val_ap = evaluate(y_val, search.predict_proba(x_val)[:, 1])["average_precision"]
        cv_df["validation_average_precision"] = tuned_val_ap
        cv_frames.append(cv_df)
        if tuned_val_ap >= best_val_ap:
            best_val_ap = tuned_val_ap
            family, feature_set = cand_family, cand_features
            champion = search.best_estimator_
            tuned_selected = True
            best_cv_params = search.best_params_
            best_cv_score = float(search.best_score_)

    pd.concat(cv_frames, ignore_index=True).to_csv(run_dir / "cross_validation.csv", index=False)

    # Calibration decision on validation Brier score
    calibrated = CalibratedClassifierCV(
        clone(champion),
        method="sigmoid",
        cv=StratifiedKFold(3, shuffle=True, random_state=int(seed) + 1),
        n_jobs=1,
    )
    calibrated.fit(x_train, y_train)
    raw_val = champion.predict_proba(x_val)[:, 1]
    cal_val = calibrated.predict_proba(x_val)[:, 1]
    raw_brier = evaluate(y_val, raw_val)["brier_score"]
    cal_brier = evaluate(y_val, cal_val)["brier_score"]
    use_calibration = cal_brier < raw_brier
    final_model = calibrated if use_calibration else champion
    val_prob = cal_val if use_calibration else raw_val

    # Threshold selection on validation data only
    selected_threshold = choose_threshold(y_val, val_prob, strategy=threshold_strategy)
    alt_acc_threshold = choose_threshold(y_val, val_prob, strategy="accuracy")
    alt_f1_threshold = choose_threshold(y_val, val_prob, strategy="f1")
    val_thresholds = [
        {
            "threshold": round(float(t), 2),
            **{k: v for k, v in evaluate(y_val, val_prob, t).items() if k in ["precision", "recall", "f1", "accuracy"]},
        }
        for t in np.arange(0.05, 1.0, 0.05)
    ]

    train_metrics = evaluate_extended(y_train, final_model.predict_proba(x_train)[:, 1], selected_threshold)
    val_metrics = evaluate_extended(y_val, val_prob, selected_threshold)

    # Phase 2: Load and evaluate holdout test split ONCE after all selections are locked
    x_test, y_test, test_ids = _load_single_split(splits_dir / "test_raw.csv")
    if (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Customer IDs overlap with holdout test split.")
    test_prob = final_model.predict_proba(x_test)[:, 1]
    test_metrics = evaluate_extended(y_test, test_prob, selected_threshold)

    plots = _save_plots(run_dir, y_test, test_prob, val_thresholds, selected_threshold)

    split_manifest_path = splits_dir / "split_manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8")) if split_manifest_path.exists() else None
    split_manifest_sha = hashlib.sha256(split_manifest_path.read_bytes()).hexdigest() if split_manifest_path.exists() else None

    prod_ref = None
    if Path(production_metadata_path).exists():
        pm = json.loads(Path(production_metadata_path).read_text(encoding="utf-8"))
        prod_ref = {
            "run_id": pm.get("run_id"),
            "model_name": pm.get("model_name"),
            "feature_set": pm.get("feature_set"),
            "threshold": pm.get("threshold"),
            "test": pm.get("test"),
        }

    selected_features = FEATURES_A if feature_set == "A" else FEATURES_B
    model_path = run_dir / "experimental_model.joblib"
    metadata = {
        "schema_version": 1,
        "experiment_version": EXPERIMENT_VERSION,
        "experimental": True,
        "deployed_to_production": False,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": split_manifest.get("source_dataset_id") if split_manifest else splits_dir.parent.name,
        "split_manifest_sha256": split_manifest_sha,
        "split_hashes": {
            name: hashlib.sha256((splits_dir / f"{name}_raw.csv").read_bytes()).hexdigest()
            for name in ["train", "validation", "test"]
        },
        "random_seed": int(seed),
        "selected_model": family,
        "feature_set": feature_set,
        "selected_features": selected_features,
        "raw_features": RAW_FEATURES,
        "tuned_selected": tuned_selected,
        "best_cv_parameters": best_cv_params,
        "best_cv_average_precision": best_cv_score,
        "calibrated": use_calibration,
        "calibration_method": "sigmoid (3 training folds)" if use_calibration else "none",
        "calibration_validation_brier": {"raw": raw_brier, "sigmoid": cal_brier},
        "threshold_strategy": threshold_strategy,
        "selected_threshold": float(selected_threshold),
        "alternative_validation_thresholds": {
            "accuracy": float(alt_acc_threshold),
            "f1": float(alt_f1_threshold),
        },
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        },
        "validation_thresholds": val_thresholds,
        "plots": plots,
        "production_champion_reference": prod_ref,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__ if lightgbm is not None else None,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    joblib.dump({"pipeline": final_model, "metadata": metadata}, model_path, compress=3)
    metadata["experimental_model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()

    (run_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (run_dir / "evaluation_report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (run_dir / "evaluation_report.md").write_text(_render_evaluation_markdown(metadata), encoding="utf-8")
    return run_dir, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--threshold-strategy", choices=["f1", "accuracy"], default="f1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir, meta = run_experiment(
        splits_dir=args.splits_dir,
        output_root=args.output_root,
        threshold_strategy=args.threshold_strategy,
        seed=args.seed,
    )
    print(json.dumps({
        "run_dir": str(out_dir),
        "selected_model": meta["selected_model"],
        "feature_set": meta["feature_set"],
        "selected_threshold": meta["selected_threshold"],
        "validation": meta["metrics"]["validation"],
        "test": meta["metrics"]["test"],
    }, indent=2))
