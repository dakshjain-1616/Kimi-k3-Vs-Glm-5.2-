# Model Explanation Report

- Task: **classification**
- Explainer: **SHAP TreeExplainer**
- Sample size used: 118

## Top 10 features (permutation importance)

| Rank | Feature | Importance (mean ± std) |
|---|---|---|
| 1 | boolean__adult_male | 0.1845 ± 0.0154 |
| 2 | numeric__fare | 0.0914 ± 0.0211 |
| 3 | numeric__pclass | 0.0407 ± 0.0077 |
| 4 | categorical_onehot__who_man | 0.0136 ± 0.0055 |
| 5 | categorical_onehot__deck_C | 0.0109 ± 0.0026 |
| 6 | numeric__age | 0.0039 ± 0.0101 |
| 7 | numeric__parch | 0.0024 ± 0.0016 |
| 8 | categorical_onehot__embarked_S | 0.0015 ± 0.0009 |
| 9 | boolean__alone | 0.0013 ± 0.0008 |
| 10 | numeric__sibsp | 0.0008 ± 0.0010 |

## Artifacts

- `reports/explanations/shap_summary.png`
- `reports/explanations/shap_bar.png`
- `reports/explanations/permutation_importance.csv`
- `reports/explanations/permutation_importance.png`
- `reports/explanations/builtin_feature_importance.csv`