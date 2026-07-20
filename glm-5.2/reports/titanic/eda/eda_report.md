# EDA Report

- **Rows:** 891
- **Columns:** 15
- **Numeric:** 2  **Categorical:** 9  **Boolean:** 4  **Datetime:** 0
- **Duplicate rows:** 107
- **Total missing cells:** 869

## Missing Values by Column

| Column | Missing Ratio |
|--------|--------------|
| deck | 77.22% |
| age | 19.87% |
| embarked | 0.22% |
| embark_town | 0.22% |

## Target Distribution

**Target:** `survived`  **Task:** `classification`

| Value | Count |
|-------|-------|
| 0 | 549 |
| 1 | 342 |

## Correlation with Target

| Feature | Corr |
|---------|------|
| pclass | -0.338 |
| fare | 0.257 |
| parch | 0.082 |
| age | -0.077 |
| sibsp | -0.035 |

## Plots

- `correlation_heatmap.png`
- `missing_heatmap.png`
- `target_distribution.png`
- `distribution_<col>.png` (per column)