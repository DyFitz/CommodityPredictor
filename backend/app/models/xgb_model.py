"""
XGBoostForecastModel - gradient boosting, quantile forecaster built on XGBoost.

Approach:

    Rather than training a single model and postprocessing residuals, this class
    trains one XGBoost model per requested quantile (e.g., 0.05, 0.50, 0.95),
    using a custom pinball loss function so each booster directly optimises its
    own quantile. At prediction time, each booster is queried and returns the mapping
    {quantile -> prediction}, exposed as convenient lower/median/upper values.

Shared feature engineering (time features, lag features, optional rolling mean)
comes from BaseForecastModel, which also enforces input consistency.

Configuration (via models.json):

Required keys used here (BaseForecastModel validates lags and rolling_window):
    - quantiles: list[float]
    - n_estimators: int
    - max_depth: int
    - learning_rate: float
    - subsample: float
    - colsample_bytree: float
    - seed: int
"""
from __future__ import annotations

from pathlib import Path                    # paths for artifacts
from datetime import timedelta              # daily recursion for future forecasts
from typing import Dict, List               # precise config/model typing
import joblib                               # persistence for model objects
import numpy as np                          # vectorised math and quantiles
import pandas as pd                         # tabular data handling
import xgboost as xgb                       # gradient boosting library

# Imports the shared base class and column name constants used everywhere
from .base_forecast_model import BaseForecastModel, DATE_COLUMN, TARGET_COLUMN


class XGBoostForecastModel(BaseForecastModel):
    """
    Forecast model that fits one XGBoost booster per quantile using pinball loss.

    The constructor validates the presence of required keys in config, stores
    XGBoost parameters, and prepares containers to hold the trained boosters.
    """
    def __init__(self, config: dict):
        """
        All parameters come from models.json (no hardcoded defaults).

        Required keys in config
            - quantiles: list[float]
            - n_estimators: int
            - max_depth: int
            - learning_rate: float
            - subsample: float
            - colsample_bytree: float
            - seed: int
            - lags: list[int]            (validated by BaseForecastModel)
            - rolling_window: int | 0    (validated by BaseForecastModel)
        """
        # Validate base hyperparameters (lags/rolling_window) via parent
        super().__init__(config)

        # Ensure all XGB specific keys exist
        required = ["quantiles", "n_estimators", "max_depth", "learning_rate",
                    "subsample", "colsample_bytree", "seed"]
        
        missing = [key for key in required if key not in config]
        if missing:
            raise ValueError(f"Missing required XGB config keys: {missing}")

        # Quantiles must be a non empty list/tuple of floats
        qs = config["quantiles"]
        if not isinstance(qs, (list, tuple)) or len(qs) == 0:
            raise ValueError("XGBoostForecastModel requires 'quantiles' as a non-empty list of floats.")
        self.quantiles: List[float] = list(qs)

        # Training rounds (boosting iterations)
        self.n_estimators = int(config["n_estimators"])

        # XGBoost parameter dictionary for xgb.train
        self.xgb_params: Dict[str, float | int] = {"objective": "reg:squarederror",
                                                   "max_depth": int(config["max_depth"]),
                                                   "eta": float(config["learning_rate"]),
                                                   "subsample": float(config["subsample"]),
                                                   "colsample_bytree": float(config["colsample_bytree"]),
                                                   "seed": int(config["seed"]),
                                                   "tree_method": "hist",
                                                   "verbosity": int(config.get("verbosity", 0)),
                                                }

        # Storage for trained boosters, one per quantile: {quantile: Booster}
        self.models: Dict[float, xgb.Booster] = {}

    @staticmethod
    def _pinball_loss(quantile: float):
        """
        Pinball (quantile) loss objective for xgb.train.

            Let residual e = (y - y_hat).
            Gradient:
            (1 - q)  if e < 0    # over prediction -> push predictions down
            -q       if e >= 0   # under prediction -> push predictions up
            Hessian:
            1        (constant per sample)

        Returns a closure objective(y_prediction, train_matrix) as expected by xgboost.
        """
        def objective(y_prediction: np.ndarray, train_matrix: xgb.DMatrix):
            y_labels = train_matrix.get_label()
            residuals = y_labels - y_prediction

            # Per sample gradient from pinball loss:
            gradient = np.where(residuals < 0.0, (1.0 - quantile), - quantile)

            # Constant hessian keeps training stable and simple
            hessian = np.ones_like(y_prediction, dtype=np.float32)
            return gradient.astype(np.float32), hessian
        
        return objective

    def fit(self, df: pd.DataFrame, trained_on: str):
        """
        Fit a separate booster for each requested quantile using pinball loss.

        Steps:

            1) Use BaseForecastModel to prepare (df_full, X, y, feature_columns)
            2) Cache feature columns and last training date for metadata
            3) Build a DMatrix once and reuse for all quantiles
            4) For each quantile:
                - set base_score to the q-th quantile of y (stabilises training)
                - train with custom pinball objective at the quantile
                - store resulting booster in self.models[quantile]
        """
        # 1) Feature engineering/alignment - returns engineered frame + X/y matrices
        df_full, X, y, feature_columns = self._prepare_training_data(df)

        # 2) Cache metadata - column order for alignment in predict(), training provenance/date
        self.feature_columns = feature_columns      # remembers exact feature order
        self.trained_on = trained_on                # store metadata passed by the manager
        self.last_trained_date = df[DATE_COLUMN].max().strftime("%Y-%m-%d") # last observed date

        # 3) Build DMatrix (XGBoost's optimised data structure) once and then reuse
        train_matrix = xgb.DMatrix(X, label = y)

        # 4) Train one booster per requested quantile
        self.models = {}    # reset container (fresh training run)
        for quantile in self.quantiles:

            # Start bias at the q-th quantile of y to stabilise early iterations
            quantile_base = float(np.quantile(y, quantile))

            # Merge base parameters with quantile specific base_score
            params_quantile = {**self.xgb_params, "base_score": quantile_base}

            # Train a booster with the custom pinball objective at this quantile
            booster = xgb.train(params=params_quantile,             # parameter dicttionary for this quantile
                                dtrain=train_matrix,                # training data (features plus labels)
                                num_boost_round=self.n_estimators,  # number of boosting iterations
                                obj=self._pinball_loss(quantile))   # custom objective closure
            
            # Store trained booster under its quantile key
            self.models[quantile] = booster

    def _closest_quantile(self, quantiles: List[float], target: float) -> float:
        """
        Return the available quantile that is numerically closest to "target".

        Parameters:

            quantiles : list[float]
                The set of quantiles this model was trained to predict (e.g., [0.05, 0.5, 0.95]).
            target : float
                The desired quantile to approximate (e.g., 0.5 for median).

        Returns:

            float
                The element of quantiles whose absolute difference from "target" is minimal.
        """
        return min(quantiles, key = lambda candidate: abs(candidate - target))

    def _feature_row_for_date(self, when: pd.Timestamp, last_known_row: pd.Series,
                              buffer: List[float], recent: List[float] | None) -> pd.DataFrame:
        """
        Build a single row DataFrame with columns exactly matching self.feature_columns:
            - time features for "when"
            - lag_ and optional roll_ from buffer/recent
            - exogenous features persisted from last_known_row
        """
        # Construct fresh time/cyclical features for the target timestamp
        time_features = self._create_time_features(pd.Series([when]))

        # Start the row as a copy to allow mutatation
        row = time_features.copy()

        # Add lag features of the target from the buffer tail
        for lag in self.lags:
            row[f"lag_{lag}"] = buffer[-lag]

        # Add rolling mean of the target if enabled - else leave NaN
        if self.rolling_window:
            row[f"roll_{self.rolling_window}"] = float(np.mean(recent)) if recent else np.nan

        # Persist exogenous feature values from the last known feature row
        for column in self.feature_columns:
            if column in row.columns:
                continue    # already provided (time/lag/roll)
            value = last_known_row.get(column, 0.0) # fallback to 0.0 if missing
            row[column] = float(value) if pd.notna(value) else 0.0

        # Ensure column order exactly matches training time feature order
        row = row[self.feature_columns]
        return row

    def predict(self, df: pd.DataFrame, target_date: str) -> dict:
        """
        Produce lower/median/upper predictions for target_date.

        Behaviour:

            - Rebuilds features exactly as in training to ensure column alignment.
            - If target_date is within the known history (<= last observed date), it
            predicts on the exact row if present, otherwise on the closest previous row.
            - If target_date is in the future, iteratively forecasts day to day,
            using the model's median prediction to advance lag/rolling buffers.

        Parameters:
            df : pd.DataFrame
                Raw dataset containing DATE_COLUMN, TARGET_COLUMN, and any exogenous features.
                This is the same schema used during training (before feature engineering).
            target_date : str
                ISO date string (YYYY-MM-DD) for which a prediction is requested.

        Returns:

            dict
                A single-day forecast dictionary:
                {
                "model": "XGBoostForecast",
                "date": "YYYY-MM-DD",
                "lower": float,         # closest available ≈ 5th percentile
                "median": float,        # closest available ≈ 50th percentile
                "upper": float,         # closest available ≈ 95th percentile
                }
        """
        # Ensure boosters are trained - otherwise prediction is invalid
        if not self.models:
            raise RuntimeError("Model not trained. Train before predicting.")

        # Rebuild features exactly as during training (ensures column alignment)
        df_full, _, _, feature_columns = self._prepare_training_data(df)
        self.feature_columns = feature_columns  # maintain the same feature order
        df_history = df_full.copy() # working frame for selection/recursion

        # Determine last known date in the history and the requested target date
        last_known = pd.to_datetime(df_history[DATE_COLUMN].max())
        target_dt = pd.to_datetime(target_date)

        # in-sample: exact row if present, else last available <= target_dt
        if target_dt <= last_known:

            # Try exact date first
            row = df_history.loc[df_history[DATE_COLUMN] == target_dt]

            # If no exact match, take the most recent row on/before the target date
            if row.empty:
                row = df_history.loc[df_history[DATE_COLUMN] <= target_dt].tail(1)

            # If still empty, no usable historical row to predict
            if row.empty:
                raise ValueError(f"No data available on or before {target_dt.date()} for prediction.")

            # Convert selected row to DMatrix and query each quantile booster
            X_row = row[self.feature_columns].to_numpy()
            predict_matrix = xgb.DMatrix(X_row)
            predictions = {quantile: float(self.models[quantile].predict(predict_matrix)[0]) for quantile in self.quantiles}

            # Choose available quantiles closest to canonical 5/50/95%
            q05 = self._closest_quantile(self.quantiles, 0.05)
            q50 = self._closest_quantile(self.quantiles, 0.50)
            q95 = self._closest_quantile(self.quantiles, 0.95)

            # Return the single day forecast dictionary
            return {"model": "XGBoostForecast",
                    "date": target_dt.strftime("%Y-%m-%d"),
                    "lower": predictions.get(q05, np.nan),
                    "median": predictions.get(q50, np.nan),
                    "upper": predictions.get(q95, np.nan),
            }

        # Recursive daily forecasting using persistence for exogenous variants
        # Extract target history as a Python list for buffer operations
        series = df_history[TARGET_COLUMN].tolist()

        # Compute the maximum lag we need to maintain in the buffer
        max_lag = max(self.lags) if self.lags else 1

        # Initialise lag buffer with the last max_lag values (or repeat last if too short)
        buffer = series[-max_lag:] if len(series) >= max_lag else [series[-1]] * max_lag

        # Prepare rolling window state if enabled (recent values up to window size)
        recent = None
        if self.rolling_window:
            window = int(self.rolling_window)
            recent = series[-window:] if len(series) >= window else series[-len(series):]

        # Persist the last known feature row to carry exogenous features forward
        last_known_row = df_history[self.feature_columns].iloc[-1]

        # Start at the day after the last known date and move forward to target_dt
        current = last_known + timedelta(days = 1)
        final = None    # will hold the most recent (last) forecast dict
        while current <= target_dt:
            # Build a one-row feature frame for the current day
            row = self._feature_row_for_date(current, last_known_row, buffer, recent)

            # Predict all configured quantiles for this row
            predict_matrix = xgb.DMatrix(row.to_numpy())
            predictions = {quantile: float(self.models[quantile].predict(predict_matrix)[0]) for quantile in self.quantiles}

            # Use the median to advance the lag/rolling buffers
            q50 = self._closest_quantile(self.quantiles, 0.50)
            median_value = predictions[q50]

            # Update lag buffer - append median and keep the last max_lag values
            buffer = (buffer + [median_value])[-max_lag:]

            # Update rolling window if enabled - append and clip to window size
            if self.rolling_window:
                recent = (recent + [median_value])[-int(self.rolling_window):] if recent else [median_value]

            # Also surface closest 5/95% as lower/upper in the response
            q05 = self._closest_quantile(self.quantiles, 0.05)
            q95 = self._closest_quantile(self.quantiles, 0.95)
            final = {"model": "XGBoostForecast",
                     "date": current.strftime("%Y-%m-%d"),
                     "lower": predictions.get(q05, np.nan),
                     "median": median_value,
                     "upper": predictions.get(q95, np.nan),
            }

            # Advance one calendar day
            current += timedelta(days = 1)

        return final

    def save(self, path: Path):
        """
        Save the trained multiquantile XGBoost model locally.

        Parameters:

            path : pathlib.Path
                Destination filename (e.g., app/models/xgb.joblib). The entire model
                object (including metadata such as feature_columns and trained_on)
                is serialised via joblib.
        """
        joblib.dump(self, path)

    def load(self, path: Path):
        """
        Load a previously saved model artifact and adopt its state.

        Parameters:

            path : pathlib.Path
                Soource filename that contains a joblib's XGBoostForecastModel object.
        """
        loaded_model = joblib.load(path)
        self.__dict__.update(loaded_model.__dict__)