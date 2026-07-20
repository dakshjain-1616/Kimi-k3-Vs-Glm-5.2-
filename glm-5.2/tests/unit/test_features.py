"""Unit tests for feature engineering pipeline."""

import numpy as np
import pandas as pd
import pytest

from mlforge.features.engine import FeatureEngineer, BoolCaster
from mlforge.config import FeatureConfig


class TestFeatureEngineer:
    def test_fit_transform_classification(self, classification_data):
        fe = FeatureEngineer(task="classification")
        X = classification_data.drop(columns=["target"])
        y = classification_data["target"]
        Xt = fe.fit_transform(X, y)
        assert isinstance(Xt, np.ndarray)
        assert Xt.shape[0] == len(X)
        assert not np.isnan(Xt).any()

    def test_transform_new_data(self, classification_data):
        fe = FeatureEngineer(task="classification")
        X = classification_data.drop(columns=["target"])
        y = classification_data["target"]
        fe.fit(X, y)
        Xt = fe.transform(X.iloc[:10])
        assert Xt.shape[0] == 10

    def test_get_feature_names(self, classification_data):
        fe = FeatureEngineer(task="classification")
        X = classification_data.drop(columns=["target"])
        y = classification_data["target"]
        fe.fit(X, y)
        names = fe.get_feature_names()
        assert isinstance(names, list)
        assert len(names) > 0

    def test_regression_task(self, regression_data):
        fe = FeatureEngineer(task="regression")
        X = regression_data.drop(columns=["target"])
        y = regression_data["target"]
        Xt = fe.fit_transform(X, y)
        assert Xt.shape[0] == len(X)
        assert not np.isnan(Xt).any()


class TestBoolCaster:
    def test_casts_bool_to_numeric(self):
        df = pd.DataFrame({"flag": [True, False, True], "num": [1, 2, 3]})
        caster = BoolCaster(boolean_cols=["flag"])
        out = caster.fit_transform(df)
        # BoolCaster casts bool to Int64 (nullable integer)
        assert str(out["flag"].dtype) == "Int64"

    def test_no_bool_cols_specified_unchanged(self):
        df = pd.DataFrame({"flag": [True, False, True], "num": [1, 2, 3]})
        caster = BoolCaster()  # no boolean_cols specified
        out = caster.fit_transform(df)
        # Without specifying boolean_cols, bool column stays as bool
        assert str(out["flag"].dtype) == "bool"

    def test_no_bool_columns_unchanged(self):
        df = pd.DataFrame({"num": [1, 2, 3], "cat": ["a", "b", "c"]})
        caster = BoolCaster(boolean_cols=["num"])
        out = caster.fit_transform(df)
        assert list(out.columns) == ["num", "cat"]
