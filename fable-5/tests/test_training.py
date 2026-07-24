"""Integration tests: trainer on synthetic data (tiny HPO budget)."""


from mlforge.data import DatasetProfiler
from mlforge.training import Trainer


def _profile(cfg, df):
    return DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
        df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
    )


def test_trainer_produces_leaderboard(clf_config, synthetic_classification_df):
    df = synthetic_classification_df
    result = Trainer(clf_config, _profile(clf_config, df)).train(df)
    assert len(result.leaderboard) == 2  # two included models
    assert result.best_model_key in {"logistic_regression", "random_forest"}
    assert (result.leaderboard["n_trials"] == 1).all()  # budget respected
    preds = result.best_pipeline.predict(result.X_test)
    assert len(preds) == len(result.X_test)


def test_trainer_deterministic_same_seed(clf_config, synthetic_classification_df):
    df = synthetic_classification_df
    r1 = Trainer(clf_config, _profile(clf_config, df)).train(df)
    r2 = Trainer(clf_config, _profile(clf_config, df)).train(df)
    col = f"cv_{r1.scoring}"
    assert r1.leaderboard[col].tolist() == r2.leaderboard[col].tolist()
    assert r1.best_model_key == r2.best_model_key


def test_split_fractions(clf_config, synthetic_classification_df):
    df = synthetic_classification_df
    trainer = Trainer(clf_config, _profile(clf_config, df))
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.split(df)
    n = len(df)
    assert abs(len(X_test) - 0.2 * n) <= 2
    assert len(X_train) + len(X_val) + len(X_test) == n
    # stratification keeps class balance similar
    assert abs(y_train.mean() - y_test.mean()) < 0.1
