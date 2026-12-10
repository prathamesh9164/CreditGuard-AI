# CreditGuard AI — Synthetic Data Quality Report

- **Generated at (UTC):** `2026-12-08T09:22:48.996163+00:00`
- **Validator version:** `1.0.0`
- **Overall status:** **WARNING**

> **Note:** All diagnostics below evaluate synthetic LLM-generated data and do not establish real-world credit-risk performance.

## Dataset: `data/raw/creditguard_synthetic_credit_risk_100k.csv`
- **Rows:** 100,000 | **Columns:** 42 | **Status:** **WARNING**

| Check | Status | Summary |
|---|---|---|
| `schema_and_types` | **PASS** | All 33 required columns present (9 supplementary raw columns). |
| `target_validity` | **PASS** | Binary target valid; default prevalence = 19.62% (19,621 / 100,000). |
| `missingness_and_duplicates` | **WARNING** | exact_duplicates=250, duplicate_ids=250, columns_with_nulls=7. |
| `ranges_and_domains` | **WARNING** | negatives=0, fractional_counts=0, invalid_employment=598, underage(<18)=97, over_limit(1-2)=880, extreme_util(>2)=120. |
| `logical_consistency` | **WARNING** | 23,692 logical consistency diagnostic flags across 7 checks. |
| `target_feature_diagnostics` | **WARNING** | Synthetic-data diagnostic: 1 feature(s) exceed single-feature ROC-AUC 0.75: missed_payment_count_12m (0.7843) |

### Logical Consistency Findings
- `utilization_vs_balance_limit_mismatch_gt_0_05`: **120** rows
- `outstanding_gt_credit_limit`: **882** rows
- `employment_years_gt_age_minus_14`: **4,406** rows
- `unemployed_with_positive_employment_years`: **6,692** rows
- `cash_advance_gt_credit_limit`: **681** rows
- `delayed_months_6m_gt_missed_12m`: **10,868** rows
- `zero_bill_with_positive_payment`: **43** rows

### Dominant Individual Features (Synthetic Diagnostic)
- `missed_payment_count_12m`: single-feature ROC-AUC = **0.7843** (Pearson r = `+0.4633`, Spearman r = `+0.4155`)

## Dataset: `data/processed/splits/train_raw.csv`
- **Rows:** 69,825 | **Columns:** 66 | **Status:** **WARNING**

| Check | Status | Summary |
|---|---|---|
| `schema_and_types` | **WARNING** | All required columns present; 9 supplementary and 24 extra columns found. |
| `target_validity` | **PASS** | Binary target valid; default prevalence = 19.60% (13,684 / 69,825). |
| `missingness_and_duplicates` | **WARNING** | 11 columns contain missing values (all <= 5.0%). |
| `ranges_and_domains` | **WARNING** | negatives=0, fractional_counts=0, invalid_employment=0, underage(<18)=0, over_limit(1-2)=618, extreme_util(>2)=88. |
| `logical_consistency` | **WARNING** | 16,577 logical consistency diagnostic flags across 7 checks. |
| `target_feature_diagnostics` | **WARNING** | Synthetic-data diagnostic: 1 feature(s) exceed single-feature ROC-AUC 0.75: missed_payment_count_12m (0.7834) |

### Logical Consistency Findings
- `utilization_vs_balance_limit_mismatch_gt_0_05`: **88** rows
- `outstanding_gt_credit_limit`: **619** rows
- `employment_years_gt_age_minus_14`: **3,017** rows
- `unemployed_with_positive_employment_years`: **4,759** rows
- `cash_advance_gt_credit_limit`: **493** rows
- `delayed_months_6m_gt_missed_12m`: **7,571** rows
- `zero_bill_with_positive_payment`: **30** rows

### Dominant Individual Features (Synthetic Diagnostic)
- `missed_payment_count_12m`: single-feature ROC-AUC = **0.7834** (Pearson r = `+0.4618`, Spearman r = `+0.4139`)

## Dataset: `data/processed/splits/validation_raw.csv`
- **Rows:** 14,962 | **Columns:** 66 | **Status:** **WARNING**

| Check | Status | Summary |
|---|---|---|
| `schema_and_types` | **WARNING** | All required columns present; 9 supplementary and 24 extra columns found. |
| `target_validity` | **PASS** | Binary target valid; default prevalence = 19.60% (2,932 / 14,962). |
| `missingness_and_duplicates` | **WARNING** | 11 columns contain missing values (all <= 5.0%). |
| `ranges_and_domains` | **WARNING** | negatives=0, fractional_counts=0, invalid_employment=0, underage(<18)=0, over_limit(1-2)=133, extreme_util(>2)=14. |
| `logical_consistency` | **WARNING** | 3,485 logical consistency diagnostic flags across 7 checks. |
| `target_feature_diagnostics` | **WARNING** | Synthetic-data diagnostic: 1 feature(s) exceed single-feature ROC-AUC 0.75: missed_payment_count_12m (0.7889) |

### Logical Consistency Findings
- `utilization_vs_balance_limit_mismatch_gt_0_05`: **14** rows
- `outstanding_gt_credit_limit`: **134** rows
- `employment_years_gt_age_minus_14`: **644** rows
- `unemployed_with_positive_employment_years`: **961** rows
- `cash_advance_gt_credit_limit`: **88** rows
- `delayed_months_6m_gt_missed_12m`: **1,635** rows
- `zero_bill_with_positive_payment`: **9** rows

### Dominant Individual Features (Synthetic Diagnostic)
- `missed_payment_count_12m`: single-feature ROC-AUC = **0.7889** (Pearson r = `+0.4661`, Spearman r = `+0.4219`)

## Dataset: `data/processed/splits/test_raw.csv`
- **Rows:** 14,963 | **Columns:** 66 | **Status:** **WARNING**

| Check | Status | Summary |
|---|---|---|
| `schema_and_types` | **WARNING** | All required columns present; 9 supplementary and 24 extra columns found. |
| `target_validity` | **PASS** | Binary target valid; default prevalence = 19.60% (2,932 / 14,963). |
| `missingness_and_duplicates` | **WARNING** | 11 columns contain missing values (all <= 5.0%). |
| `ranges_and_domains` | **WARNING** | negatives=0, fractional_counts=0, invalid_employment=0, underage(<18)=0, over_limit(1-2)=127, extreme_util(>2)=18. |
| `logical_consistency` | **WARNING** | 3,495 logical consistency diagnostic flags across 7 checks. |
| `target_feature_diagnostics` | **WARNING** | Synthetic-data diagnostic: 1 feature(s) exceed single-feature ROC-AUC 0.75: missed_payment_count_12m (0.7843) |

### Logical Consistency Findings
- `utilization_vs_balance_limit_mismatch_gt_0_05`: **18** rows
- `outstanding_gt_credit_limit`: **127** rows
- `employment_years_gt_age_minus_14`: **644** rows
- `unemployed_with_positive_employment_years`: **964** rows
- `cash_advance_gt_credit_limit`: **98** rows
- `delayed_months_6m_gt_missed_12m`: **1,640** rows
- `zero_bill_with_positive_payment`: **4** rows

### Dominant Individual Features (Synthetic Diagnostic)
- `missed_payment_count_12m`: single-feature ROC-AUC = **0.7843** (Pearson r = `+0.4672`, Spearman r = `+0.4161`)

## Split Integrity
- **Status:** **PASS** — ID overlaps=0, schema_consistent=True, target_rates={'train': 0.195976, 'validation': 0.195963, 'test': 0.19595}, large_mean_shifts=0.
- **Rows per split:** {'train': 69825, 'validation': 14962, 'test': 14963}
- **Target prevalence per split:** {'train': 0.195976, 'validation': 0.195963, 'test': 0.19595}
- **Cross-split ID overlaps:** None
