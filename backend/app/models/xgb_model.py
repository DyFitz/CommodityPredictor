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
        self.quantiles: list[float] = list(qs)

        # Training rounds (boosting iterations)
        self.n_estimators = int(config["n_estimators"])

        # XGBoost parameter dictionary for xgb.train
        self.xgb_params: dict[str, float | int] = {"objective": "reg:squarederror",
                                                   "max_depth": int(config["max_depth"]),
                                                   "eta": float(config["learning_rate"]),
                                                   "subsample": float(config["subsample"]),
                                                   "colsample_bytree": float(config["colsample_bytree"]),
                                                   "seed": int(config["seed"]),
                                                   "tree_method": "hist",
                                                   "verbosity": int(config.get("verbosity", 0)),
                                                }

        # Storage for trained boosters, one per quantile: {quantile: Booster}
        self.models: dict[float, xgb.Booster] = {}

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
            hessian = np.ones_like(y_prediction, dtype = np.float32)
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

    def _closest_quantile(self, quantiles: list[float], target: float) -> float:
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

    def predict(self, df: pd.DataFrame, target_date: str) -> dict:
        """
        Produce lower/median/upper predictions for a given target date.

        Parameters:

            df : pd.DataFrame
                Raw dataset with DATE_COLUMN / TARGET_COLUMN and exogenous features.
            target_date : str
                ISO date string (YYYY-MM-DD).

        Returns:

            dict
                For in-sample: {"model": "XGBoostForecast", "date": "...", "lower": None, "median": actual, "upper": None}.
                For future:    {"model": "XGBoostForecast", "date": "...", "lower": q05, "median": q50, "upper": q95, "trajectory": [...]}.
        """
        if not self.models:
            raise RuntimeError("Model not trained. Train before predicting.")

        # Recreate engineered matrices exactly as used in training (keeps column order stable)
        df_full, _, _, feature_columns = self._prepare_training_data(df)
        self.feature_columns = feature_columns

        # Work on a copy to avoid accidental mutation of the prepared frame
        df_history = df_full.copy()

        # Boundary dates - last observed date in the CSV and the requested target date
        last_known = pd.to_datetime(df_history[DATE_COLUMN].max())
        target_dt = pd.to_datetime(target_date)

        if target_dt <= last_known:
            # In sample path - select the exact date if present, otherwise the closest previous row
            row = df_history.loc[df_history[DATE_COLUMN] == target_dt]
            if row.empty:
                row = df_history.loc[df_history[DATE_COLUMN] <= target_dt].tail(1)
            if row.empty:
                raise ValueError(f"No data available on or before {target_dt.date()} for prediction.")

            # Report the actual observed value without intervals
            actual = float(row[TARGET_COLUMN].iloc[0])
            return {"model": "XGBoostForecast",
                    "date": target_dt.strftime("%Y-%m-%d"),
                    "lower": None,
                    "median": actual,   # actual observed value
                    "upper": None}

        # Future dates - recursive forecasting day to day
        series = df_history[TARGET_COLUMN].tolist()

        # Compute the largest lag to know how many previous values are required
        max_lag = max(self.lags) if self.lags else 1
        buffer = series[-max_lag:] if len(series) >= max_lag else [series[-1]] * max_lag

        # Rolling window seed - most recent valuess
        recent = None
        if self.rolling_window:
            window = int(self.rolling_window)
            recent = series[-window:] if len(series) >= window else series[-len(series):]

        # Keep the last known row to carry forward static exogenous features if needed
        last_known_row = df_history[self.feature_columns].iloc[-1]

        # Walk forward 1 day at a time until the requested target date is hit
        current = last_known + timedelta(days = 1)
        final = None
        trajectory: list[dict] = []     # collect all daily forecasts for downstream plotting

        while current <= target_dt:
            # Build a single engineered row for the future date using lag/rolling buffers
            row = self._feature_row_for_date(current, last_known_row, buffer, recent)

            # Predict with each quantile specific booster
            predict_matrix = xgb.DMatrix(row.to_numpy())
            predictions = {quantile: float(self.models[quantile].predict(predict_matrix)[0]) for quantile in self.quantiles}

            # Choose the available quantiles closest to 5%/50%/95% 
            q05 = self._closest_quantile(self.quantiles, 0.05)
            q50 = self._closest_quantile(self.quantiles, 0.50)
            q95 = self._closest_quantile(self.quantiles, 0.95)

            # Feed the median back into lag/rolling buffers to step time forward
            median_value = predictions[q50]
            buffer = (buffer + [median_value])[-max_lag:]
            if self.rolling_window:
                recent = (recent + [median_value])[-int(self.rolling_window):] if recent else [median_value]

            # Assemble the daily result for this forecast date
            day_result = {"model": "XGBoostForecast",
                          "date": current.strftime("%Y-%m-%d"),
                          "lower": predictions.get(q05, np.nan),
                          "median": median_value,
                          "upper": predictions.get(q95, np.nan)}
            
            trajectory.append(day_result)
            
            final = day_result                  # remember the latest step
            current += timedelta(days = 1)      # next day

        # Return the last day's forecast (target_dt) and include the full future trajectory
        final_with_path = dict(final)
        final_with_path["trajectory"] = trajectory
        return final_with_path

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