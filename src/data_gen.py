"""Deterministic synthetic credit-risk dataset generator for CreditGuard AI."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .data_validate import ALL_RAW_COLUMNS, ID_COLUMN
    from .preprocessing import BILLS, DELAYS, EMPLOYMENT_TYPES, PAYMENTS, TARGET
except (ImportError, ValueError):
    from src.data_validate import ALL_RAW_COLUMNS, ID_COLUMN
    from src.preprocessing import BILLS, DELAYS, EMPLOYMENT_TYPES, PAYMENTS, TARGET

GENERATOR_VERSION = "1.0.0"
DEFAULT_CONFIG_PATH = ROOT / "configs" / "synthetic_scenarios.json"

GENDERS = ["Male", "Female", "Other"]
GENDER_PROBS = [0.49, 0.49, 0.02]
EDUCATIONS = ["High School", "Graduate", "University", "Postgraduate", "Other"]
EDUCATION_PROBS = [0.20, 0.30, 0.28, 0.17, 0.05]
MARITAL_STATUSES = ["Single", "Married", "Divorced", "Widowed"]
MARITAL_PROBS = [0.38, 0.48, 0.10, 0.04]
REGIONS = ["North", "South", "East", "West", "Central"]
REGION_PROBS = [0.22, 0.22, 0.20, 0.20, 0.16]


def load_and_validate_config(config_path):
    config_text = Path(config_path).read_text(encoding="utf-8")
    config = json.loads(config_text)
    profiles = config.get("profiles", {})
    if not profiles:
        raise ValueError("Scenario config must define at least one borrower profile.")
    total_weight = sum(float(p["weight"]) for p in profiles.values())
    if not np.isclose(total_weight, 1.0, atol=1e-6):
        raise ValueError(f"Profile mixture weights must sum to 1.0 (got {total_weight:.6f}).")
    prev = float(config.get("target_prevalence", 0.20))
    if not 0.01 <= prev <= 0.50:
        raise ValueError(f"target_prevalence must be between 0.01 and 0.50 (got {prev}).")
    max_util = float(config.get("over_limit_max_utilization", 1.25))
    if not 1.0 <= max_util <= 1.25:
        raise ValueError(f"over_limit_max_utilization must be in [1.0, 1.25] (got {max_util}).")
    return config, hashlib.sha256(config_text.encode("utf-8")).hexdigest()


def _sigmoid(x):
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _solve_intercept(linear_score, target_prevalence):
    low, high = -15.0, 15.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        if float(_sigmoid(linear_score + mid).mean()) < target_prevalence:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _standardize(arr):
    std = float(np.std(arr))
    if std < 1e-9:
        return np.zeros_like(arr, dtype=float)
    return (arr - float(np.mean(arr))) / std


def _inject_noise(df, rng, noise_cfg):
    noisy = df.copy()
    n = len(noisy)

    # 1. Missing values in selected columns
    miss_rate = float(noise_cfg.get("missing_rate", 0.02))
    for col in ["education", "marital_status", "monthly_income", "employment_years",
                "credit_utilization", "bill_amt_m1", "payment_amt_m1"]:
        mask = rng.random(n) < miss_rate
        noisy.loc[mask, col] = np.nan

    # 2. Dirty category strings
    dirty_rate = float(noise_cfg.get("dirty_category_rate", 0.01))
    emp_mask = rng.random(n) < dirty_rate
    noisy.loc[emp_mask & (noisy["employment_type"] == "Self-employed"), "employment_type"] = "self employed"
    edu_mask = rng.random(n) < dirty_rate
    noisy.loc[edu_mask & (noisy["education"] == "Graduate"), "education"] = " graduate "
    reg_mask = rng.random(n) < dirty_rate
    noisy.loc[reg_mask & (noisy["region"] == "West"), "region"] = "WEST "

    # 3. Selected inconsistent values
    incons_rate = float(noise_cfg.get("inconsistency_rate", 0.01))
    inc_mask = rng.random(n) < incons_rate
    if inc_mask.any():
        noisy.loc[inc_mask, "credit_utilization"] = np.clip(
            noisy.loc[inc_mask, "credit_utilization"].fillna(0.5) + 0.35, 0.05, 1.95
        ).round(4)

    # 4. Duplicate rows
    dup_rate = float(noise_cfg.get("duplicate_row_rate", 0.0025))
    n_dups = int(round(n * dup_rate))
    if n_dups > 0 and n > 0:
        dup_idx = rng.choice(n, size=min(n_dups, n), replace=False)
        noisy = pd.concat([noisy, noisy.iloc[dup_idx]], ignore_index=True)

    return noisy


def generate_synthetic_dataset(rows=1000, seed=42, config_path=DEFAULT_CONFIG_PATH, inject_noise=False):
    """Deterministically generate a synthetic credit-risk DataFrame matching ALL_RAW_COLUMNS."""
    if rows < 10:
        raise ValueError("rows must be at least 10.")

    config, config_sha256 = load_and_validate_config(config_path)
    rng = np.random.default_rng(int(seed))
    profiles = config["profiles"]
    profile_names = list(profiles.keys())
    profile_weights = [float(profiles[k]["weight"]) for k in profile_names]
    assigned_profiles = rng.choice(profile_names, size=rows, p=profile_weights)

    max_over_limit = float(config.get("over_limit_max_utilization", 1.25))

    age = np.zeros(rows, dtype=int)
    employment_type = np.empty(rows, dtype=object)
    monthly_income = np.zeros(rows, dtype=float)
    employment_years = np.zeros(rows, dtype=float)
    credit_limit = np.zeros(rows, dtype=float)
    credit_utilization = np.zeros(rows, dtype=float)
    current_outstanding = np.zeros(rows, dtype=float)
    debt_to_income = np.zeros(rows, dtype=float)
    account_tenure_months = np.zeros(rows, dtype=int)
    num_credit_cards = np.zeros(rows, dtype=int)
    num_active_loans = np.zeros(rows, dtype=int)
    credit_inquiries_6m = np.zeros(rows, dtype=int)
    missed_payment_count_12m = np.zeros(rows, dtype=int)
    collections_history = np.zeros(rows, dtype=int)
    cash_advance_6m = np.zeros(rows, dtype=float)
    minimum_payment_ratio = np.zeros(rows, dtype=float)
    avg_monthly_spend = np.zeros(rows, dtype=float)
    transactions_6m = np.zeros(rows, dtype=int)
    delays = np.zeros((rows, 6), dtype=int)
    bills = np.zeros((rows, 6), dtype=float)
    payments = np.zeros((rows, 6), dtype=float)

    for pname in profile_names:
        idx = np.where(assigned_profiles == pname)[0]
        k = len(idx)
        if k == 0:
            continue
        p = profiles[pname]

        age_k = rng.integers(int(p["age_range"][0]), int(p["age_range"][1]) + 1, size=k)
        age[idx] = age_k

        emp_k = rng.choice(EMPLOYMENT_TYPES, size=k, p=p["employment_probs"])
        employment_type[idx] = emp_k

        inc_k = rng.lognormal(mean=float(p["income_lognormal"][0]), sigma=float(p["income_lognormal"][1]), size=k)
        inc_k = np.clip(inc_k, 9000.0, 2_000_000.0).round(2)
        monthly_income[idx] = inc_k

        # Employment years: 0 for Unemployed, otherwise bounded by age - 18
        max_emp_years = np.maximum(0.0, age_k - 18.0)
        emp_y_k = np.round(rng.uniform(0.0, 1.0, size=k) * np.minimum(40.0, max_emp_years), 1)
        emp_y_k[emp_k == "Unemployed"] = 0.0
        employment_years[idx] = emp_y_k

        # Account tenure bounded by adulthood duration and 180 months
        max_tenure = np.clip((age_k - 18) * 12 + 6, 1, 180)
        account_tenure_months[idx] = rng.integers(1, max_tenure + 1)

        mult_k = rng.uniform(float(p["limit_income_mult"][0]), float(p["limit_income_mult"][1]), size=k)
        lim_k = np.clip(inc_k * mult_k, 10000.0, 1_500_000.0).round(2)
        credit_limit[idx] = lim_k

        util_k = rng.beta(float(p["utilization_beta"][0]), float(p["utilization_beta"][1]), size=k)
        util_k = np.clip(util_k, 0.01, 0.995)
        over_prob = float(p.get("over_limit_prob", 0.0))
        if over_prob > 0.0:
            over_mask = rng.random(k) < over_prob
            util_k[over_mask] = rng.uniform(1.01, max_over_limit, size=int(over_mask.sum()))

        out_k = np.round(lim_k * util_k, 2)
        current_outstanding[idx] = out_k
        credit_utilization[idx] = np.round(out_k / lim_k, 4)

        dti_k = rng.uniform(float(p["dti_range"][0]), float(p["dti_range"][1]), size=k).round(4)
        debt_to_income[idx] = dti_k

        num_credit_cards[idx] = rng.integers(int(p["cards_range"][0]), int(p["cards_range"][1]) + 1, size=k)
        num_active_loans[idx] = np.clip(rng.poisson(float(p["loans_lambda"]), size=k), 0, 8)
        credit_inquiries_6m[idx] = np.clip(rng.poisson(float(p["inquiries_lambda"]), size=k), 0, 9)
        collections_history[idx] = (rng.random(k) < float(p["collections_prob"])).astype(int)

        missed_probs = np.array(p["missed_12m_probs"], dtype=float)
        missed_probs = missed_probs / missed_probs.sum()
        missed_k = rng.choice(np.arange(len(missed_probs)), size=k, p=missed_probs)
        missed_payment_count_12m[idx] = missed_k

        # Cash advance <= credit_limit
        has_ca = rng.random(k) < float(p["cash_advance_prob"])
        ca_k = np.zeros(k, dtype=float)
        ca_k[has_ca] = np.round(rng.uniform(0.01, 0.25, size=int(has_ca.sum())) * lim_k[has_ca], 2)
        cash_advance_6m[idx] = np.minimum(ca_k, lim_k)

        min_pay_k = np.round(rng.uniform(0.05, 0.25, size=k), 4)
        minimum_payment_ratio[idx] = min_pay_k

        spend_k = np.round(np.clip(inc_k * rng.uniform(0.15, 0.55, size=k), 500.0, 450_000.0), 2)
        avg_monthly_spend[idx] = spend_k
        transactions_6m[idx] = np.clip(rng.integers(12, 68, size=k), 12, 67)

        # Monthly bills & payments (6 months)
        cov_k = rng.uniform(float(p["coverage_range"][0]), float(p["coverage_range"][1]), size=(k, 6))
        bill_noise = rng.uniform(0.82, 1.08, size=(k, 6))
        base_bill = np.maximum(out_k[:, None], spend_k[:, None])
        bills_k = np.round(np.maximum(0.0, base_bill * bill_noise), 2)
        payments_k = np.round(np.where(bills_k > 0, bills_k * cov_k, 0.0), 2)
        bills[idx] = bills_k
        payments[idx] = payments_k

        # Monthly delays: enforce delayed_months_6m <= missed_payment_count_12m
        sev_probs = np.array(p["delay_severity_probs"], dtype=float)
        sev_probs = sev_probs / sev_probs.sum()
        delays_k = np.zeros((k, 6), dtype=int)
        for local_i in range(k):
            m12 = int(missed_k[local_i])
            if m12 <= 0:
                continue
            max_6m = min(6, m12)
            # Sample how many of the 12m missed payments fell in the recent 6m window
            n_del_6m = int(rng.integers(0, max_6m + 1))
            if n_del_6m > 0:
                chosen_months = rng.choice(6, size=n_del_6m, replace=False)
                severities = rng.choice([1, 2, 3, 4], size=n_del_6m, p=sev_probs)
                delays_k[local_i, chosen_months] = severities
        delays[idx] = delays_k

    # Multi-factor logistic risk model for target_generation
    avg_delay = delays.mean(axis=1)
    total_bills = bills.sum(axis=1)
    total_payments = payments.sum(axis=1)
    pay_coverage = np.where(total_bills > 0, total_payments / np.maximum(total_bills, 1.0), 1.0)
    out_to_inc = current_outstanding / np.maximum(monthly_income, 1.0)

    rw = config["risk_weights"]
    linear_score = (
        float(rw["credit_utilization"]) * _standardize(credit_utilization)
        + float(rw["debt_to_income"]) * _standardize(debt_to_income)
        + float(rw["missed_payment_count_12m"]) * _standardize(missed_payment_count_12m)
        + float(rw["average_repayment_delay"]) * _standardize(avg_delay)
        + float(rw["low_payment_coverage"]) * _standardize(1.0 - np.clip(pay_coverage, 0.0, 1.5))
        + float(rw["outstanding_to_income"]) * _standardize(np.clip(out_to_inc, 0.0, 10.0))
        + float(rw["credit_inquiries_6m"]) * _standardize(credit_inquiries_6m)
        + float(rw["collections_history"]) * _standardize(collections_history)
        + rng.normal(0.0, float(rw.get("noise_std", 0.65)), size=rows)
    )
    intercept = _solve_intercept(linear_score, float(config["target_prevalence"]))
    probs = _sigmoid(linear_score + intercept)
    default_next_month = (rng.random(rows) < probs).astype(int)

    df = pd.DataFrame({
        ID_COLUMN: [f"CUST{i + 1:07d}" for i in range(rows)],
        "age": age,
        "gender": rng.choice(GENDERS, size=rows, p=GENDER_PROBS),
        "education": rng.choice(EDUCATIONS, size=rows, p=EDUCATION_PROBS),
        "marital_status": rng.choice(MARITAL_STATUSES, size=rows, p=MARITAL_PROBS),
        "employment_type": employment_type,
        "region": rng.choice(REGIONS, size=rows, p=REGION_PROBS),
        "monthly_income": monthly_income,
        "employment_years": employment_years,
        "credit_limit": credit_limit,
        "credit_utilization": credit_utilization,
        "current_outstanding": current_outstanding,
        "debt_to_income": debt_to_income,
        "account_tenure_months": account_tenure_months,
        "num_credit_cards": num_credit_cards,
        "num_active_loans": num_active_loans,
        "credit_inquiries_6m": credit_inquiries_6m,
        "cash_advance_6m": cash_advance_6m,
        "missed_payment_count_12m": missed_payment_count_12m,
        "collections_history": collections_history,
        "minimum_payment_ratio": minimum_payment_ratio,
        "avg_monthly_spend": avg_monthly_spend,
        "transactions_6m": transactions_6m,
        TARGET: default_next_month,
    })
    for i, col in enumerate(BILLS):
        df[col] = bills[:, i]
    for i, col in enumerate(PAYMENTS):
        df[col] = payments[:, i]
    for i, col in enumerate(DELAYS):
        df[col] = delays[:, i]

    df = df[ALL_RAW_COLUMNS]
    if inject_noise:
        df = _inject_noise(df, rng, config.get("noise_injection", {}))

    return df, config, config_sha256


def write_generated_dataset(
    rows=1000,
    seed=42,
    config_path=DEFAULT_CONFIG_PATH,
    output_dir=ROOT / "data" / "generated" / "creditguard_v2",
    dataset_id=None,
    inject_noise=False,
    overwrite=False,
):
    """Generate dataset CSV and dataset_manifest.json without silently overwriting existing data."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory '{output_dir}' already exists and is not empty. "
            "Choose a new --output-dir or pass --overwrite explicitly."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    df, config, config_sha256 = generate_synthetic_dataset(
        rows=rows,
        seed=seed,
        config_path=config_path,
        inject_noise=inject_noise,
    )

    resolved_id = dataset_id or output_dir.name
    csv_path = output_dir / f"{resolved_id}.csv"
    df.to_csv(csv_path, index=False)
    csv_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    manifest = {
        "dataset_id": resolved_id,
        "generator_version": GENERATOR_VERSION,
        "schema_version": int(config.get("schema_version", 1)),
        "random_seed": int(seed),
        "config_sha256": config_sha256,
        "csv_sha256": csv_sha256,
        "csv_file": csv_path.name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "noise_injected": bool(inject_noise),
        "target_prevalence": round(float(df[TARGET].mean()), 6),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return csv_path, manifest_path, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "generated" / "creditguard_v2",
    )
    parser.add_argument("--dataset-id", type=str, default=None)
    parser.add_argument("--inject-noise", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        csv_file, manifest_file, info = write_generated_dataset(
            rows=args.rows,
            seed=args.seed,
            config_path=args.config,
            output_dir=args.output_dir,
            dataset_id=args.dataset_id,
            inject_noise=args.inject_noise,
            overwrite=args.overwrite,
        )
        print(json.dumps({"csv": str(csv_file), "manifest": str(manifest_file), **info}, indent=2))
    except (FileExistsError, ValueError) as err:
        parser.exit(2, f"Error: {err}\n")
