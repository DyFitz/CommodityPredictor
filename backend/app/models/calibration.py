"""
Calibration - makes the 5-95% forecast band hold the real price about 90% of the time.

Why it is needed:

    Forecasts step forward one day at a time and feed each median back in as if it were
    the real price. Each step's band therefore only reflects one day of uncertainty, so
    the band stays as narrow as a 1-day band even 90 days out. On the sample data the
    uncalibrated QRF band held the real price 92% of the time one day ahead but only
    42% of the time 30 days ahead.

What this module does (split conformal calibration, per horizon):

    1) Pick forecast start dates ("origins") every few days across the last part of the
       training data (up to a year).
    2) For each block of origins, fit a copy of the model on data before the block only,
       so it never sees the prices it is about to forecast.
    3) From every origin, forecast up to CALIBRATION_HORIZON steps ahead, exactly as the
       app does, and record the error (real price minus median) at each step.
    4) For each horizon h, the 5th and 95th percentiles of those errors become the band:
           lower = median + 5th percentile of errors at h
           upper = median + 95th percentile of errors at h
       Widths are forced to never shrink as h grows.
    5) Beyond the calibrated horizon, the last widths grow with the square root of time.

The models and their medians are unchanged; only the band around the median is replaced.
Calibration assumes future errors look like past ones, so coverage is approximate.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from .base_forecast_model import DATE_COLUMN, TARGET_COLUMN

logger = logging.getLogger(__name__)

CALIBRATION_HORIZON = 90    # steps calibrated directly from errors; later steps are extrapolated
ORIGIN_STRIDE = 5           # rows between forecast start dates
CALIBRATION_SPAN = 365      # at most this many of the latest rows are used for start dates
REFITS = 6                  # model copies, each trained on data before its block of start dates
MIN_ERRORS = 20             # fewest errors needed to estimate a horizon's percentiles
LOWER_PCT, UPPER_PCT = 0.05, 0.95


def _feature_rows(model, whens: list, last_rows: pd.DataFrame, buffers: np.ndarray,
                  recents: np.ndarray | None) -> np.ndarray:
    """
    Build one feature row per start date at once, matching model._feature_row_for_date:
    time features for the step date, lags and the rolling mean from the fed-back medians,
    and outside drivers held at their value on the start date.
    """
    rows = last_rows.copy()     # outside drivers, already in model.feature_columns order
    time_features = model._create_time_features(pd.Series(whens))
    for column in time_features.columns:
        if column in rows.columns:
            rows[column] = time_features[column].to_numpy()
    for lag in model.lags:
        rows[f"lag_{lag}"] = buffers[:, -lag]
    if recents is not None:
        rows[f"roll_{model.rolling_window}"] = recents.mean(axis = 1)
    return rows[model.feature_columns].to_numpy(dtype = float)


def median_paths(model, df_full: pd.DataFrame, origins: list[int], horizon: int):
    """
    Forecast "horizon" steps ahead from several start rows at once, feeding medians back
    in exactly as predict() does. All start rows advance together, so each step needs
    only one model call.

    Returns (medians, dates), each of shape (n_origins, horizon).
    """
    max_lag = max(model.lags) if model.lags else 1
    window = int(model.rolling_window) if model.rolling_window else 0
    prices = df_full[TARGET_COLUMN].to_numpy(dtype = float)
    dates = pd.to_datetime(df_full[DATE_COLUMN]).tolist()

    # Seed buffers from the real prices up to each start row (as predict() does)
    buffers = np.array([prices[max(0, i + 1 - max_lag): i + 1] if i + 1 >= max_lag
                        else np.full(max_lag, prices[i]) for i in origins])
    recents = np.array([prices[i + 1 - window: i + 1] for i in origins]) if window else None
    last_rows = df_full[model.feature_columns].iloc[origins].reset_index(drop = True)
    last_rows = last_rows.astype(float).fillna(0.0)     # missing drivers become 0.0, as in predict()
    current = [model._next_step(dates[i]) for i in origins]

    medians = np.empty((len(origins), horizon))
    step_dates = [[None] * horizon for _ in origins]
    for h in range(horizon):
        X = _feature_rows(model, current, last_rows, buffers, recents)
        lows, mids, highs = (np.asarray(values, dtype = float) for values in model._three_quantiles(model._predict_rows(X)))
        median = np.median(np.vstack([lows, mids, highs]), axis = 0)    # middle of the sorted triple
        medians[:, h] = median
        for j in range(len(origins)):
            step_dates[j][h] = current[j]
            current[j] = model._next_step(current[j])
        buffers = np.column_stack([buffers[:, 1:], median])
        if window:
            recents = np.column_stack([recents[:, 1:], median])
    return medians, step_dates


def calibrate_intervals(model, df: pd.DataFrame) -> dict | None:
    """
    Measure forecast errors on past data and return per-horizon band offsets, or None
    when there is too little data (the model then keeps its own band).

    "model" must already be fitted on the full data; copies of it are fitted on earlier data.
    """
    df_full, _, _, _ = model._prepare_training_data(df.copy())
    n_rows = len(df_full)
    horizon = min(CALIBRATION_HORIZON, n_rows // 6)
    span = min(CALIBRATION_SPAN, n_rows // 2)
    origins = list(range(n_rows - span, n_rows - 1, ORIGIN_STRIDE))
    if horizon < 5 or len(origins) < MIN_ERRORS:
        logger.info("Calibration skipped: not enough data (%d rows).", n_rows)
        return None

    actual_by_date = dict(zip(pd.to_datetime(df_full[DATE_COLUMN]), df_full[TARGET_COLUMN]))
    raw_dates = pd.to_datetime(df[DATE_COLUMN], errors = "coerce")
    errors: list[list[float]] = [[] for _ in range(horizon)]

    for block in np.array_split(np.array(origins), REFITS):
        if len(block) == 0:
            continue
        cutoff = df_full[DATE_COLUMN].iloc[int(block[0])]
        copy = type(model)(model.config)
        try:
            copy.fit(df.loc[raw_dates <= cutoff].copy(), "calibration", calibrate = False)
            copy._check_feature_columns(model.feature_columns)
        except ValueError as error:
            logger.warning("Calibration block before %s skipped: %s", cutoff, error)
            continue

        medians, step_dates = median_paths(copy, df_full, [int(i) for i in block], horizon)
        for path, path_dates in zip(medians, step_dates):
            for h, (median, when) in enumerate(zip(path, path_dates)):
                actual = actual_by_date.get(when)
                if actual is not None and np.isfinite(actual):
                    errors[h].append(float(actual) - median)

    lower, upper = [], []
    for errors_at_h in errors:
        if len(errors_at_h) < MIN_ERRORS:
            break
        lower.append(float(np.quantile(errors_at_h, LOWER_PCT)))
        upper.append(float(np.quantile(errors_at_h, UPPER_PCT)))
    if not lower:
        logger.info("Calibration skipped: too few forecast errors could be measured.")
        return None

    # The band must contain the median and must not narrow as the horizon grows
    lower = np.minimum.accumulate(np.minimum(lower, 0.0)).tolist()
    upper = np.maximum.accumulate(np.maximum(upper, 0.0)).tolist()
    logger.info("Calibrated intervals over %d horizons from %d start dates.", len(lower), len(origins))
    return {"lower": lower, "upper": upper, "origins": len(origins)}


def calibrated_band(calibration: dict, step: int, median: float) -> tuple[float, float]:
    """
    Band for forecast step "step" (1 = the first forecast day).

    Steps beyond the calibrated range keep the last widths, scaled by the square root
    of time, as a random walk's uncertainty would grow.
    """
    lower, upper = calibration["lower"], calibration["upper"]
    calibrated = len(lower)
    if step <= calibrated:
        return median + lower[step - 1], median + upper[step - 1]
    scale = math.sqrt(step / calibrated)
    return median + lower[-1] * scale, median + upper[-1] * scale
