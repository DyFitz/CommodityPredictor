"""
Tests for the bug fixes made after the dissertation was submitted (see CHANGELOG.md).

Each test names the defect it guards against. Models are built directly with a small
configuration so the whole file runs in a few seconds.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.models.qrf_model import QRFModel
from app.models.xgb_model import XGBoostForecastModel
from app.services.combine_csv import CombineCSV

SMALL = {"lags": [1, 2, 5], "rolling_window": 5, "quantiles": [0.05, 0.5, 0.95]}
QRF_CONFIG = {**SMALL, "n_estimators": 30, "max_depth": 6, "min_samples_split": 4,
              "min_samples_leaf": 2, "n_jobs": 1, "random_state": 0}
XGB_CONFIG = {**SMALL, "n_estimators": 60, "max_depth": 3, "learning_rate": 0.1,
              "subsample": 1.0, "colsample_bytree": 1.0, "seed": 0}
MODELS = [(QRFModel, QRF_CONFIG), (XGBoostForecastModel, XGB_CONFIG)]


def _series(freq: str = "D", periods: int = 400) -> pd.DataFrame:
    """A noisy upward-trending price with two extra feature columns."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-02", periods = periods, freq = freq)
    price = 100 + np.cumsum(rng.normal(0.1, 1.0, periods))
    return pd.DataFrame({"date": dates, "spot_price": price,
                         "rainfall": rng.uniform(0, 10, periods), "temperature": rng.uniform(10, 30, periods)})


@pytest.mark.parametrize("cls, config", MODELS)
def test_median_tracks_the_price(cls, config):
    """B01/B02: in-sample medians follow the series instead of sitting near one level."""
    df = _series()
    model = cls(config)
    model.fit(df.copy(), "test")
    _, X, y, _ = model._prepare_training_data(df.copy())
    if cls is QRFModel:
        median = model._rf_quantiles(X)[0.5]
    else:
        import xgboost as xgb
        median = model.models[0.5].predict(xgb.DMatrix(X))
    spread = y.max() - y.min()
    assert median.max() - median.min() > 0.8 * spread


@pytest.mark.parametrize("cls, config", MODELS)
def test_intervals_are_ordered(cls, config):
    """B06: every forecast step has lower <= median <= upper."""
    df = _series()
    model = cls(config)
    model.fit(df.copy(), "test")
    target = (df["date"].max() + pd.Timedelta(days = 30)).strftime("%Y-%m-%d")
    for step in model.predict(df.copy(), target)["trajectory"]:
        assert step["lower"] <= step["median"] <= step["upper"]


@pytest.mark.parametrize("cls, config", MODELS)
def test_reordered_columns_give_the_same_forecast(cls, config):
    """B04: column order in the CSV no longer changes the forecast."""
    df = _series()
    model = cls(config)
    model.fit(df.copy(), "test")
    target = (df["date"].max() + pd.Timedelta(days = 10)).strftime("%Y-%m-%d")
    first = model.predict(df.copy(), target)
    second = model.predict(df[["temperature", "rainfall", "spot_price", "date"]].copy(), target)
    assert first["median"] == pytest.approx(second["median"])
    assert first["lower"] == pytest.approx(second["lower"])


@pytest.mark.parametrize("cls, config", MODELS)
def test_changed_columns_are_refused(cls, config):
    """B04: data with different feature columns is an error, not a silent wrong forecast."""
    df = _series()
    model = cls(config)
    model.fit(df.copy(), "test")
    target = (df["date"].max() + pd.Timedelta(days = 5)).strftime("%Y-%m-%d")
    with pytest.raises(ValueError, match = "columns differ"):
        model.predict(df.rename(columns = {"rainfall": "humidity"}), target)


@pytest.mark.parametrize("cls, config", MODELS)
def test_business_day_data_skips_weekends(cls, config):
    """B05: weekday-only data is forecast on weekdays; calendar data on every day."""
    weekdays = _series(freq = "B")
    model = cls(config)
    model.fit(weekdays.copy(), "test")
    target = (weekdays["date"].max() + pd.Timedelta(days = 14)).strftime("%Y-%m-%d")
    days = pd.to_datetime([step["date"] for step in model.predict(weekdays.copy(), target)["trajectory"]])
    assert (days.day_of_week < 5).all() and len(days) == 10

    daily = _series(freq = "D")
    model = cls(config)
    model.fit(daily.copy(), "test")
    target = (daily["date"].max() + pd.Timedelta(days = 14)).strftime("%Y-%m-%d")
    assert len(model.predict(daily.copy(), target)["trajectory"]) == 14


@pytest.mark.parametrize("cls, config", MODELS)
def test_far_future_dates_are_refused(cls, config):
    """B03 (part): a date years ahead is refused instead of freezing the backend."""
    df = _series()
    model = cls(config)
    model.fit(df.copy(), "test")
    target = (df["date"].max() + pd.Timedelta(days = 3650)).strftime("%Y-%m-%d")
    with pytest.raises(ValueError, match = "too far ahead"):
        model.predict(df.copy(), target)


def test_rolling_mean_excludes_the_price_being_predicted():
    """The rolling-mean feature for a row uses only earlier prices (it used to include the target)."""
    df = _series()
    model = QRFModel(QRF_CONFIG)
    full, _, _, _ = model._prepare_training_data(df.copy())
    window = QRF_CONFIG["rolling_window"]
    prices = full["spot_price"].to_numpy()
    rolling = full[f"roll_{window}"].to_numpy()
    original = df.set_index("date")["spot_price"]
    last_date = full["date"].iloc[-1]
    expected = original.loc[:last_date].iloc[-window - 1:-1].mean()
    assert rolling[-1] == pytest.approx(expected)
    assert rolling[-1] != pytest.approx(original.loc[:last_date].iloc[-window:].mean())


@pytest.mark.parametrize("cls, config", MODELS)
def test_calibrated_band_widens_with_horizon(cls, config):
    """Calibration: the band contains the median and widens further ahead (it used to stay flat)."""
    df = _series()
    model = cls(config)
    model.fit(df.copy(), "test")
    assert model.calibration is not None
    target = (df["date"].max() + pd.Timedelta(days = 60)).strftime("%Y-%m-%d")
    path = model.predict(df.copy(), target)["trajectory"]
    width = [step["upper"] - step["lower"] for step in path]
    assert all(step["lower"] <= step["median"] <= step["upper"] for step in path)
    assert width[-1] > width[0]
    assert all(later >= earlier - 1e-9 for earlier, later in zip(width, width[1:]))


def test_calibration_is_skipped_on_short_data():
    """With too little history the model keeps its own band instead of failing."""
    df = _series(periods = 80)
    model = QRFModel(QRF_CONFIG)
    model.fit(df.copy(), "test")
    assert model.calibration is None


class _Upload:
    """Minimal stand-in for FastAPI's UploadFile."""
    def __init__(self, name: str, text: str):
        self.filename = name
        self.file = io.BytesIO(text.encode("utf-8"))


def test_repeated_dates_do_not_multiply_rows(tmp_path: Path):
    """B10: two files of three rows over two dates combine into two rows, with a warning."""
    first = "date,a\n2025-01-01,1\n2025-01-01,2\n2025-01-02,3\n"
    second = "date,b\n2025-01-01,10\n2025-01-02,20\n2025-01-02,30\n"
    service = CombineCSV(base_directory = tmp_path)
    service.save_uploads([_Upload("first.csv", first), _Upload("second.csv", second)], dedup = False)
    combined = pd.read_csv(service.combine())
    assert len(combined) == 2
    assert combined["a"].tolist() == [2, 3] and combined["b"].tolist() == [10, 30]
    assert len(service.warnings) == 2


def test_bad_date_names_file_row_and_value(tmp_path: Path):
    """B15: an unreadable date is reported with its file, row and value."""
    text = "date,a\n2025-01-01,1\nnot-a-date,2\n2025-01-03,3\n"
    service = CombineCSV(base_directory = tmp_path)
    service.save_uploads([_Upload("prices.csv", text)], dedup = False)
    with pytest.raises(ValueError) as error:
        service.combine()
    message = str(error.value)
    assert "prices" in message and "row 3" in message and "not-a-date" in message
