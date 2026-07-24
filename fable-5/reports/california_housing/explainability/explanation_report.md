# Explanation Report — catboost

## Shap

| Feature | Importance |
|---------|------------|
| numeric__Latitude | 0.492136 |
| numeric__Longitude | 0.427274 |
| numeric__MedInc | 0.375526 |
| numeric__AveOccup | 0.191026 |
| numeric__AveRooms | 0.136242 |
| numeric__HouseAge | 0.048728 |
| numeric__Population | 0.027036 |
| numeric__AveBedrms | 0.022212 |

![shap](shap_summary.png)

## Native Importance

| Feature | Importance |
|---------|------------|
| numeric__MedInc | 31.134738 |
| numeric__Latitude | 22.781599 |
| numeric__Longitude | 19.225755 |
| numeric__AveOccup | 13.576 |
| numeric__HouseAge | 5.367058 |
| numeric__AveRooms | 3.893092 |
| numeric__Population | 2.043997 |
| numeric__AveBedrms | 1.977761 |

![native_importance](feature_importance.png)

## Permutation Importance

| Feature | Importance |
|---------|------------|
| Latitude | 1.175706 |
| Longitude | 1.123264 |
| MedInc | 0.326254 |
| AveOccup | 0.135142 |
| AveRooms | 0.092858 |
| HouseAge | 0.036601 |
| AveBedrms | 0.011855 |
| Population | -0.000178 |

![permutation_importance](permutation_importance.png)
