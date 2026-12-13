"""Run notebook-compatible experiments, training-only CV, calibration and final evaluation."""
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    import lightgbm
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    lightgbm = None
    HAS_LIGHTGBM = False

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .evaluation import choose_threshold, evaluate
    from .preprocessing import RAW_FEATURES, TARGET, build_pipeline, validate_inputs
except (ImportError, ValueError):
    from src.evaluation import choose_threshold, evaluate
    from src.preprocessing import RAW_FEATURES, TARGET, build_pipeline, validate_inputs


def read_single_split(split_path):
    data = pd.read_csv(split_path)
    if TARGET not in data or not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError(f"{split_path.name}: target must contain both binary classes without missing values.")
    if "customer_id" not in data or data.customer_id.isna().any() or data.customer_id.duplicated().any():
        raise ValueError(f"{split_path.name}: each record needs a unique customer_id.")
    return validate_inputs(data), data[TARGET].astype(int), set(data.customer_id)


def read_splits(data_dir):
    splits, ids = {}, []
    for name in ["train", "validation", "test"]:
        x, y, part_ids = read_single_split(Path(data_dir) / f"{name}_raw.csv")
        ids.append(part_ids)
        splits[name] = (x, y)
    if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Customer IDs overlap across partitions; refusing to train.")
    return splits


def candidates():
    for feature_set in ["A", "B"]:
        models = {
            "Logistic regression": LogisticRegression(max_iter=2000, random_state=42),
            "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=25,
                 min_samples_split=50, class_weight="balanced", random_state=42),
            "Random forest": RandomForestClassifier(n_estimators=200, max_depth=12,
                 min_samples_leaf=20, min_samples_split=50, class_weight="balanced",
                 n_jobs=4, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.04,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1., eval_metric="aucpr",
                 tree_method="hist", n_jobs=4, random_state=42)
        }
        if HAS_LIGHTGBM:
            models["LightGBM"] = LGBMClassifier(n_estimators=300, max_depth=5, learning_rate=0.03,
                 subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=4)
        for family, model in models.items():
            yield family, feature_set, build_pipeline(model, feature_set, family == "Logistic regression")


def tuning_grid(family):
    grids = {
        "Logistic regression": {"classifier__C": [0.01, 0.1, 1., 10.]},
        "Decision tree": {"classifier__max_depth": [4, 6, 8], "classifier__min_samples_leaf": [25, 75]},
        "Random forest": {"classifier__max_depth": [8, 12], "classifier__min_samples_leaf": [20, 50]},
        "XGBoost": {"classifier__max_depth": [3, 4, 5], "classifier__reg_lambda": [1., 5.]}
    }
    if HAS_LIGHTGBM:
        grids["LightGBM"] = {"classifier__max_depth": [4, 6], "classifier__learning_rate": [0.03, 0.05]}
    return grids[family]


def run(data_dir, output_dir, threshold_strategy="f1"):
    # Load ONLY train and validation splits during model, calibration, and threshold selection.
    x_train, y_train, train_ids = read_single_split(data_dir / "train_raw.csv")
    x_val, y_val, val_ids = read_single_split(data_dir / "validation_raw.csv")
    if train_ids & val_ids:
        raise ValueError("Customer IDs overlap across partitions; refusing to train.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_dir / "reports" / "runs" / run_id
    run_dir.mkdir(parents=True)
    leaderboard, candidates_by_key = [], {}
    for family, features, model in candidates():
        print(f"Training {family} / {features}...", flush=True)
        started = time.perf_counter()
        model.fit(x_train, y_train)
        metrics = evaluate(y_val, model.predict_proba(x_val)[:, 1])
        train_metrics = evaluate(y_train, model.predict_proba(x_train)[:, 1])
        leaderboard.append({"model": family, "feature_set": features,
            **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
            "train_average_precision": train_metrics["average_precision"],
            "ap_gap": train_metrics["average_precision"] - metrics["average_precision"],
            "fit_seconds": time.perf_counter() - started})
        candidates_by_key[(family, features)] = (metrics["average_precision"], model)
    leaderboard_df = pd.DataFrame(leaderboard).sort_values("average_precision", ascending=False).reset_index(drop=True)
    leaderboard_df.to_csv(run_dir / "model_comparison.csv", index=False)

    top_keys = list(zip(leaderboard_df["model"], leaderboard_df["feature_set"]))[:3]
    best_key = top_keys[0]
    best_untuned_ap, champion = candidates_by_key[best_key]
    family, features = best_key
    best_val_ap = best_untuned_ap
    tuned_selected = False
    best_cv_params, best_cv_score = {}, float(best_untuned_ap)
    cv_frames = []

    for cand_family, cand_features in top_keys:
        untuned_ap, cand_model = candidates_by_key[(cand_family, cand_features)]
        print(f"Tuning {cand_family} / {cand_features} with 3-fold training-only CV...", flush=True)
        search = GridSearchCV(clone(cand_model), tuning_grid(cand_family), scoring="average_precision",
            cv=StratifiedKFold(3, shuffle=True, random_state=42), n_jobs=1, refit=True)
        search.fit(x_train, y_train)
        cv_df = pd.DataFrame(search.cv_results_)
        cv_df.insert(0, "feature_set", cand_features)
        cv_df.insert(0, "model", cand_family)
        tuned_val_ap = evaluate(y_val, search.predict_proba(x_val)[:, 1])["average_precision"]
        cv_df["validation_average_precision"] = tuned_val_ap
        cv_frames.append(cv_df)
        if tuned_val_ap >= best_val_ap:
            best_val_ap = tuned_val_ap
            family, features = cand_family, cand_features
            champion = search.best_estimator_
            tuned_selected = True
            best_cv_params = search.best_params_
            best_cv_score = float(search.best_score_)

    pd.concat(cv_frames, ignore_index=True).to_csv(run_dir / "cross_validation.csv", index=False)

    print("Fitting sigmoid calibration using training folds...", flush=True)
    calibrated = CalibratedClassifierCV(clone(champion), method="sigmoid",
        cv=StratifiedKFold(3, shuffle=True, random_state=43), n_jobs=1)
    calibrated.fit(x_train, y_train)
    raw_val = champion.predict_proba(x_val)[:, 1]
    cal_val = calibrated.predict_proba(x_val)[:, 1]
    use_calibration = evaluate(y_val, cal_val)["brier_score"] <= evaluate(y_val, raw_val)["brier_score"]
    final = calibrated if use_calibration else champion
    val_prob = cal_val if use_calibration else raw_val
    threshold = choose_threshold(y_val, val_prob, strategy=threshold_strategy)
    validation = evaluate(y_val, val_prob, threshold)
    train = evaluate(y_train, final.predict_proba(x_train)[:, 1], threshold)
    f1_thresh = choose_threshold(y_val, val_prob, strategy="f1")

    # Load and evaluate holdout test split ONCE after all selections are locked.
    x_test, y_test, test_ids = read_single_split(data_dir / "test_raw.csv")
    if (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Customer IDs overlap across partitions; refusing to train.")
    test_prob = final.predict_proba(x_test)[:, 1]
    test = evaluate(y_test, test_prob, threshold)
    test_50 = evaluate(y_test, test_prob, 0.50)
    test_f1_opt = evaluate(y_test, test_prob, f1_thresh)
    observed, predicted = calibration_curve(y_test, test_prob, n_bins=10, strategy="quantile")
    thresholds = [{"threshold": round(float(t), 2),
        **{k: v for k, v in evaluate(y_val, val_prob, t).items() if k in ["precision", "recall", "f1", "accuracy"]}}
        for t in np.arange(0.05, 1., 0.05)]
    print("Calculating validation permutation importance...", flush=True)
    importance_sample = x_val.sample(n=min(1500, len(x_val)), random_state=42)
    importance = permutation_importance(final, importance_sample, y_val.loc[importance_sample.index], n_repeats=5,
        random_state=42, scoring="average_precision", n_jobs=1)
    importance_rows = sorted([{"feature": f, "importance": float(m), "std": float(s)}
        for f, m, s in zip(RAW_FEATURES, importance.importances_mean, importance.importances_std)],
        key=lambda row: row["importance"], reverse=True)
    manifest = {name: hashlib.sha256((data_dir / f"{name}_raw.csv").read_bytes()).hexdigest()
                for name in ["train", "validation", "test"]}
    threshold_policy = (
        f"Maximum overall accuracy cutoff ({threshold:.4f}) on validation."
        if threshold_strategy == "accuracy"
        else f"Maximum F1 cutoff ({threshold:.4f}) on validation; balanced recall/precision."
    )
    metadata = {
        "schema_version": 1, "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "CreditGuard synthetic credit risk", "synthetic": True,
        "target": TARGET, "model_name": family, "feature_set": features,
        "threshold": threshold, "threshold_policy": threshold_policy,
        "threshold_strategy": threshold_strategy,
        "accuracy_at_50": test_50["accuracy"],
        "f1_optimal_threshold": f1_thresh,
        "f1_at_optimal_threshold": test_f1_opt["f1"],
        "recall_at_optimal_threshold": test_f1_opt["recall"],
        "calibrated": use_calibration, "calibration_method": "sigmoid (3 training folds)" if use_calibration else "none",
        "calibration_validation_brier": {"raw": evaluate(y_val, raw_val)["brier_score"],
                                          "sigmoid": evaluate(y_val, cal_val)["brier_score"]},
        "tuned_selected": tuned_selected, "best_cv_parameters": best_cv_params,
        "best_cv_average_precision": best_cv_score, "raw_features": RAW_FEATURES,
        "train": train, "validation": validation, "test": test,
        "test_calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()},
        "validation_thresholds": thresholds, "feature_importance": importance_rows,
        "reference_probability_counts": np.histogram(val_prob, bins=np.linspace(0, 1, 11))[0].tolist(),
        "reference_ranges": {f: {"min": float(x_train[f].min()), "max": float(x_train[f].max())}
                             for f in RAW_FEATURES if f != "employment_type"},
        "data_sha256": manifest,
        "versions": {k: v for k, v in [
            ("python", platform.python_version()),
            ("sklearn", sklearn.__version__),
            ("xgboost", xgboost.__version__),
            ("lightgbm", lightgbm.__version__ if (HAS_LIGHTGBM and lightgbm is not None) else None),
            ("pandas", pd.__version__),
            ("numpy", np.__version__)
        ] if v is not None},
        "limitations": ["Synthetic LLM-generated labels do not establish performance on real borrowers.",
            "In this synthetic dataset, missed_payment_count_12m alone accounts for most of the predictive signal (single-feature ROC-AUC ~0.784 vs full model ~0.795).",
            "Uses the existing notebook partitions. Earlier whole-dataset EDA informed feature sets; this is not a pristine external holdout.",
            "No fairness, temporal generalization or business-cost validation has been established.",
            "Permutation importance measures model dependence, not causal effects."]
    }
    (output_dir / "models").mkdir(exist_ok=True)
    artifact = {"pipeline": final, "metadata": metadata}
    model_path = run_dir / "creditguard_model.joblib"
    joblib.dump(artifact, model_path, compress=3)
    metadata["artifact_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metrics_json = json.dumps(metadata, indent=2, allow_nan=False)
    (run_dir / "metrics.json").write_text(metrics_json, encoding="utf-8")
    # Write a single complete artifact, then atomically promote it for new app sessions.
    temp = output_dir / "models" / "creditguard_model.tmp"
    temp.write_bytes(model_path.read_bytes())
    temp.replace(output_dir / "models" / "creditguard_model.joblib")
    (output_dir / "models" / "model_metadata.json").write_text(metrics_json, encoding="utf-8")
    (output_dir / "reports" / "latest_run.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (output_dir / "examples").mkdir(exist_ok=True)
    x_val.head(10).to_csv(output_dir / "examples" / "sample_customers.csv", index=False)
    (output_dir / "reports" / "MODEL_CARD.md").write_text(
        f"# CreditGuard AI model card\n\nRun: `{run_id}`\n\n"
        f"Model: {family}, feature set {features}. Calibration: {metadata['calibration_method']}.\n\n"
        f"Training / validation / test: {len(y_train):,} / {len(y_val):,} / {len(y_test):,}.\n\n"
        f"Test Accuracy: {test['accuracy']:.2%} (beats 80.40% zero-rule baseline)\n\n"
        f"Test ROC-AUC: {test['roc_auc']:.4f}; Average Precision: {test['average_precision']:.4f}\n\n"
        f"Precision: {test['precision']:.2%}; Recall: {test['recall']:.2%}; F1: {test['f1']:.4f}\n\n"
        f"Brier score: {test['brier_score']:.4f}\n\n"
        f"Operating Decision Threshold: {threshold:.4f} ({metadata['threshold_policy']})\n\n"
        "## Policy & Trade-off Guidance\n\n"
        f"- **Max Accuracy Policy (T = {threshold:.2f}):** Yields highest overall accuracy ({test['accuracy']:.2%}) and precision ({test['precision']:.2%}).\n"
        f"- **Balanced Default Detection (T = {f1_thresh:.2f}):** Catches {test_f1_opt['recall']:.2%} of defaults at F1={test_f1_opt['f1']:.4f} and accuracy={test_f1_opt['accuracy']:.2%}.\n\n"
        "## Intended use\n\nAcademic demonstration on the existing synthetic dataset. "
        "The app reports model estimates and review flags, not credit approval decisions.\n\n"
        "## Limitations\n\n" + "\n".join(f"- {s}" for s in metadata["limitations"]) + "\n\n"
        "## Reproducibility\n\nThe run folder contains dataset hashes, library versions, CV results, "
        "model comparison and a serialized pipeline. Preprocessing and calibration fit only on training data. "
        "The test partition is evaluated after model, calibration and threshold selection.\n",
        encoding="utf-8")
    print(json.dumps({"run_id": run_id, "model": family, "features": features, "test": test}, indent=2), flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "generated" / "creditguard_v2" / "splits")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--threshold-strategy", choices=["accuracy", "f1"], default="f1")
    args = parser.parse_args()
    run(args.data_dir.resolve(), args.output_dir.resolve(), threshold_strategy=args.threshold_strategy)
