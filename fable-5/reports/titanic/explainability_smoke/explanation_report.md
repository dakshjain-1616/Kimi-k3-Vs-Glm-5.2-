# Explanation Report — lightgbm

## Shap

| Feature | Importance |
|---------|------------|
| low_card__who_man | 0.830366 |
| numeric__pclass | 0.403765 |
| boolean__adult_male | 0.365436 |
| numeric__fare | 0.33008 |
| numeric__age | 0.196409 |
| low_card__deck_C | 0.139225 |
| low_card__class_Third | 0.125565 |
| low_card__sex_female | 0.100205 |
| low_card__embarked_S | 0.085238 |
| low_card__sex_male | 0.053773 |

![shap](shap_summary.png)

## Native Importance

| Feature | Importance |
|---------|------------|
| numeric__fare | 1246.0 |
| numeric__age | 1045.0 |
| numeric__pclass | 203.0 |
| low_card__embarked_S | 116.0 |
| numeric__sibsp | 110.0 |
| low_card__who_man | 110.0 |
| low_card__deck_C | 110.0 |
| low_card__class_Second | 66.0 |
| low_card__embarked_C | 65.0 |
| boolean__alone | 65.0 |

![native_importance](feature_importance.png)

## Permutation Importance

| Feature | Importance |
|---------|------------|
| who | 0.126257 |
| pclass | 0.032402 |
| adult_male | 0.027933 |
| fare | 0.026816 |
| age | 0.018994 |
| deck | 0.011173 |
| sex | 0.004469 |
| alone | 0.003352 |
| class | 0.002235 |
| embark_town | 0.001117 |

![permutation_importance](permutation_importance.png)
