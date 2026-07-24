# Explanation Report — xgboost

## Shap

| Feature | Importance |
|---------|------------|
| low_card__who_man | 0.9310669898986816 |
| numeric__pclass | 0.46102800965309143 |
| numeric__fare | 0.24502600729465485 |
| low_card__sex_female | 0.2025890052318573 |
| low_card__deck_C | 0.15372300148010254 |
| low_card__embarked_S | 0.15074500441551208 |
| numeric__sibsp | 0.13185299932956696 |
| numeric__age | 0.1205729991197586 |
| boolean__adult_male | 0.05021199956536293 |
| low_card__embark_town_Southampton | 0.014411999844014645 |

![shap](shap_summary.png)

## Native Importance

| Feature | Importance |
|---------|------------|
| low_card__who_man | 0.313168 |
| boolean__adult_male | 0.230899 |
| numeric__pclass | 0.07928 |
| low_card__sex_female | 0.068868 |
| low_card__class_Third | 0.044189 |
| low_card__deck_C | 0.034842 |
| low_card__embark_town_Southampton | 0.033828 |
| numeric__sibsp | 0.033582 |
| low_card__embarked_S | 0.029689 |
| numeric__fare | 0.024847 |

![native_importance](feature_importance.png)

## Permutation Importance

| Feature | Importance |
|---------|------------|
| who | 0.168715 |
| pclass | 0.07486 |
| age | 0.026816 |
| deck | 0.025698 |
| sex | 0.024581 |
| fare | 0.021229 |
| sibsp | 0.020112 |
| embarked | 0.006704 |
| adult_male | 0.003352 |
| alone | 0.002235 |

![permutation_importance](permutation_importance.png)
