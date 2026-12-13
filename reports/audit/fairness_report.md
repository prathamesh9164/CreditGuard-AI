# CreditGuard V2 — Subgroup Fairness Audit Report

- **Audit timestamp (UTC):** `2026-12-10T09:22:05.037219+00:00`
- **Dataset ID:** `creditguard_v2` (100% LLM-generated synthetic data)
- **Model artifact SHA-256:** `2b77066740716a0d79b029102676e76550b67cb20a07dfe2034037c1571d0483`
- **Split manifest SHA-256:** `47ba619a3dc550524c6d8e17ec39531bd824475b784183fc0f81b213bcae3793`
- **Selected threshold:** `0.2626` (unchanged)
- **Minimum group size for disparity ratios:** `100`

> **Disclaimer:** Demographic attributes (`age`, `gender`, `education`, `marital_status`, `region`) are audited only and are **not** model inputs (`employment_type` is the only categorical feature in `RAW_FEATURES`). Synthetic subgroup results do **not** establish real-world fairness or disparate-impact compliance.

## Attribute: `age_band`

| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| `45-59` | 5,261 | True | 20.22% | 27.28% (26.1%–28.5%) | 44.88% | 60.53% (57.6%–63.4%) | 18.85% | 39.47% | 76.98% |
| `30-44` | 5,040 | True | 20.34% | 26.15% (25.0%–27.4%) | 47.57% | 61.17% (58.2%–64.1%) | 17.21% | 38.83% | 78.39% |
| `18-29` | 2,387 | True | 26.77% | 36.53% (34.6%–38.5%) | 46.90% | 64.01% (60.2%–67.6%) | 26.49% | 35.99% | 70.97% |
| `60+` | 2,312 | True | 13.02% | 9.90% (8.8%–11.2%) | 38.43% | 29.24% (24.4%–34.6%) | 7.01% | 70.76% | 84.69% |

- **Disparity Summary (`n >= 100`, largest ref: `45-59`, min/max selection: `60+` / `18-29`):** Selection-rate diff = `0.2663`, Parity ratio (`min/max`) = `0.271133`, TPR diff = `0.3477`, FPR diff = `0.1948`.

## Attribute: `gender`

| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| `Male` | 7,420 | True | 19.77% | 24.92% (23.9%–25.9%) | 44.94% | 56.65% (54.1%–59.2%) | 17.10% | 43.35% | 77.71% |
| `Female` | 7,288 | True | 20.66% | 26.37% (25.4%–27.4%) | 47.09% | 60.09% (57.6%–62.5%) | 17.59% | 39.91% | 77.80% |
| `Other` | 292 | True | 19.18% | 28.42% (23.6%–33.9%) | 38.55% | 57.14% (44.1%–69.2%) | 21.61% | 42.86% | 74.32% |

- **Disparity Summary (`n >= 100`, largest ref: `Male`, min/max selection: `Male` / `Other`):** Selection-rate diff = `0.0351`, Parity ratio (`min/max`) = `0.876671`, TPR diff = `0.0345`, FPR diff = `0.0451`.

## Attribute: `employment_type`

| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| `Salaried` | 8,384 | True | 17.66% | 19.44% (18.6%–20.3%) | 45.46% | 50.03% (47.5%–52.6%) | 12.88% | 49.97% | 80.57% |
| `Self-employed` | 2,525 | True | 22.53% | 32.20% (30.4%–34.0%) | 45.02% | 64.32% (60.3%–68.2%) | 22.85% | 35.68% | 74.26% |
| `Business owner` | 1,643 | True | 17.29% | 20.21% (18.3%–22.2%) | 43.98% | 51.41% (45.6%–57.2%) | 13.69% | 48.59% | 80.28% |
| `Contract` | 1,540 | True | 27.34% | 39.81% (37.4%–42.3%) | 48.94% | 71.26% (66.8%–75.4%) | 27.97% | 28.74% | 71.82% |
| `Unemployed` | 908 | True | 30.18% | 51.32% (48.1%–54.6%) | 46.14% | 78.47% (73.2%–82.9%) | 39.59% | 21.53% | 65.86% |

- **Disparity Summary (`n >= 100`, largest ref: `Salaried`, min/max selection: `Salaried` / `Unemployed`):** Selection-rate diff = `0.3188`, Parity ratio (`min/max`) = `0.378823`, TPR diff = `0.2843`, FPR diff = `0.2671`.

## Attribute: `education`

| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| `Graduate` | 4,514 | True | 20.56% | 25.37% (24.1%–26.7%) | 46.03% | 56.79% (53.6%–59.9%) | 17.23% | 43.21% | 77.43% |
| `University` | 4,172 | True | 21.21% | 25.55% (24.3%–26.9%) | 48.69% | 58.64% (55.4%–61.8%) | 16.64% | 41.36% | 78.12% |
| `High School` | 2,906 | True | 19.13% | 26.70% (25.1%–28.3%) | 42.65% | 59.53% (55.4%–63.5%) | 18.94% | 40.47% | 76.94% |
| `Postgraduate` | 2,684 | True | 19.63% | 25.97% (24.3%–27.7%) | 44.76% | 59.20% (55.0%–63.3%) | 17.85% | 40.80% | 77.65% |
| `Other` | 724 | True | 18.37% | 23.48% (20.5%–26.7%) | 46.47% | 59.40% (50.9%–67.4%) | 15.40% | 40.60% | 79.97% |

- **Disparity Summary (`n >= 100`, largest ref: `Graduate`, min/max selection: `Other` / `High School`):** Selection-rate diff = `0.0322`, Parity ratio (`min/max`) = `0.879315`, TPR diff = `0.0274`, FPR diff = `0.0354`.

## Attribute: `marital_status`

| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| `Married` | 7,235 | True | 20.55% | 25.56% (24.6%–26.6%) | 46.84% | 58.24% (55.7%–60.7%) | 17.10% | 41.76% | 77.83% |
| `Single` | 5,619 | True | 19.61% | 25.56% (24.4%–26.7%) | 44.64% | 58.17% (55.2%–61.0%) | 17.60% | 41.83% | 77.65% |
| `Divorced` | 1,500 | True | 20.73% | 25.87% (23.7%–28.1%) | 47.16% | 58.84% (53.3%–64.2%) | 17.24% | 41.16% | 77.80% |
| `Widowed` | 646 | True | 19.97% | 28.02% (24.7%–31.6%) | 43.09% | 60.47% (51.8%–68.5%) | 19.92% | 39.53% | 76.16% |

- **Disparity Summary (`n >= 100`, largest ref: `Married`, min/max selection: `Single` / `Widowed`):** Selection-rate diff = `0.0246`, Parity ratio (`min/max`) = `0.912112`, TPR diff = `0.0230`, FPR diff = `0.0282`.

## Attribute: `region`

| Group | N | Eligible (>=100) | Default Prev. | Selection Rate | Precision | Recall (TPR) | FPR | FNR | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| `North` | 3,362 | True | 20.73% | 25.46% (24.0%–27.0%) | 48.72% | 59.83% (56.1%–63.4%) | 16.47% | 40.17% | 78.61% |
| `South` | 3,267 | True | 20.14% | 26.32% (24.8%–27.9%) | 44.53% | 58.21% (54.4%–61.9%) | 18.28% | 41.79% | 76.98% |
| `East` | 2,994 | True | 19.41% | 25.52% (24.0%–27.1%) | 43.72% | 57.49% (53.4%–61.4%) | 17.82% | 42.51% | 77.39% |
| `West` | 2,976 | True | 20.43% | 25.44% (23.9%–27.0%) | 47.82% | 59.54% (55.6%–63.4%) | 16.68% | 40.46% | 78.46% |
| `Central` | 2,401 | True | 20.20% | 25.70% (24.0%–27.5%) | 44.08% | 56.08% (51.6%–60.4%) | 18.01% | 43.92% | 76.76% |

- **Disparity Summary (`n >= 100`, largest ref: `North`, min/max selection: `West` / `South`):** Selection-rate diff = `0.0089`, Parity ratio (`min/max`) = `0.966304`, TPR diff = `0.0375`, FPR diff = `0.0181`.
