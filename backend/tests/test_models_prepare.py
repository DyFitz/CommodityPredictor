"""
What is verified:
    - lag/rolling trimming removes the correct number of early rows;
    - forward fill happens on exogenous features;
    - the resulting feature matrix uses a stable, expected column order.

Note: created a minimal concrete subclass (DummyModel) only to instantiate
BaseForecastModel and access its protected helper _prepare_training_data.
fit/predict/save/load is not accessed here.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from app.models.base_forecast_model import BaseForecastModel, DATE_COLUMN, TARGET_COLUMN


class DummyModel(BaseForecastModel):
    """
    Minimal concrete implementation to satisfy the abstract interface so the
    test can call `_prepare_training_data`. All methods below are no-ops; the
    test never calls them. Underscore-args are used to avoid "unused" warnings.
    """

    def fit(self, _df, _trained_on):
        # No training needed for this test
        return self

    def predict(self, _df, _target_date):
        # Not used in this test
        return None

    def save(self, _path):
        # Not used in this test
        return None

    def load(self, _path):
        # Not used in this test
        return self

def test_prepare_training_data_shapes_and_columns():
    """
    Build a tiny frame with gaps in exogenous features to exercise forward fill.
    Assert shapes and required feature columns after lag/rolling transforms.
    """
    # Create an 8 row daily series with two exogenous features (exo1/exo2).
    df = pd.DataFrame({DATE_COLUMN: pd.date_range("2024-01-01", periods = 8, freq = "D"),
                       TARGET_COLUMN: np.arange(100, 108, dtype=float),
                       "exo1": [1, np.nan, np.nan, 4, 5, 6, 7, 8],
                       "exo2": [10, 11, np.nan, 13, 14, 15, 16, 17]})

    # Use small lags/rolling to make the expected size easy to reason about
    model = DummyModel(config = {"lags": [1, 2], "rolling_window": 3})

    # This is the function under test: it returns the cleaned frame,
    # the training matrix X, the target y, and the exact feature order used.
    df_full, X, y, feature_columns = model._prepare_training_data(df)

    # With lags [1, 2] and a 3-row rolling mean of the previous prices (shifted by one),
    # the first 3 rows lack a full window and are dropped -> 8 - 3 = 5
    assert len(df_full) == 5
    assert X.shape[0] == 5 and y.shape[0] == 5

    # Feature columns must include time features, exo1/2, lags, and roll_3
    assert "lag_1" in feature_columns and "lag_2" in feature_columns
    assert "roll_3" in feature_columns
    assert "exo1" in feature_columns and "exo2" in feature_columns

    # Forward fill
    assert not df_full["exo1"].isna().any()

    # Training matrix columns match feature_columns exactly
    assert list(df_full[feature_columns].columns) == feature_columns