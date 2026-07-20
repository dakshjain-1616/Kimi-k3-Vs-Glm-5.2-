"""Framework-wide constants."""

TASK_CLASSIFICATION = "classification"
TASK_REGRESSION = "regression"

TYPE_NUMERIC = "numeric"
TYPE_CATEGORICAL = "categorical"
TYPE_BOOLEAN = "boolean"
TYPE_DATETIME = "datetime"

CLASSIFICATION_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
REGRESSION_METRICS = ["mae", "rmse", "r2"]

DEFAULT_RANDOM_SEED = 42
HIGH_CARDINALITY_THRESHOLD = 50
ID_UNIQUE_RATIO_THRESHOLD = 0.95
