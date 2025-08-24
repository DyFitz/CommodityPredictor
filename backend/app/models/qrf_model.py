"""
Quantile Random Forest forecaster with empirical prediction intervals.

This class adapts scikit-learn's RandomForestRegressor (as scikit.garden is depreciated) 
to approximate (QRF) behaviour by:
    - tTraining a single random forest on the prepared feature set;
    - Taking the distribution of each tree's prediction per sample;
    - Computing empirical quantiles (e.g., 5%, 50%, 95%) from that distribution.

Key points:

    - Inherits common feature engineering from BaseForecastModel (time/lag/rolling);
    - Detects predictors from the input DataFrame (all non date, non target columns);
    - Produces both in-sample (historical) and recursive out-of-sample forecasts;
    - Returns lower/median/upper intervals based on configured quantiles.

Config (expected keys in the config dict).

- Common (handled in BaseForecastModel): lags and rolling_window.
- QRF-specific:
        n_estimators, max_depth, min_samples_split, min_samples_leaf,
        n_jobs, random_state, quantiles (e.g. [0.05, 0.5, 0.95])
"""


from pathlib import Path            # artifact save/load paths
from datetime import timedelta      # day by day recursion for future dates
import numpy as np                  # vectorised math and quantiles
import pandas as pd                 # tabular data frame
import joblib                       # model persistence

from sklearn.ensemble import RandomForestRegressor  # base forest model

# Imports the shared base class and column name constants used everywhere
from .base_forecast_model import BaseForecastModel, DATE_COLUMN, TARGET_COLUMN


class QRFModel(BaseForecastModel):
    """
    Quantile Random Forest forecaster.

    The constructor validates the QRF specific keys in config, stores the
    quantiles, and prepares a RandomForestRegressor instance with those
    hyperparameters. Feature engineering and input validation are delegated
    to BaseForecastModel.
    """
    def __init__(self, config: dict):
        """
        Parameters:

        config : dict
            Configuration dict (loaded by ModelManager from models.json).
            Must include all keys in required_keys below.
        """
        # Initialise the base class first (validates lags/rolling_window presence)
        super().__init__(config)

        # Ensure all QRF specific keys exist in the configuration
        required_keys = ["n_estimators", "max_depth", "min_samples_split",
                         "min_samples_leaf", "n_jobs", "random_state", "quantiles"]
        
        missing = [key for key in required_keys if key not in config]
        if missing:
            raise ValueError(f"Missing required QRF config keys: {missing}")

        # Keep the original configuration dictionary accessible for later use
        self.config = config

        # Build a RandomForestRegressor with the provided hyperparameters
        # (Recreated again in fit() to ensure numeric types are enforced)
        self.model = RandomForestRegressor(n_estimators = config["n_estimators"],
                                           max_depth = config["max_depth"],
                                           min_samples_split = config["min_samples_split"],
                                           min_samples_leaf = config["min_samples_leaf"],
                                           n_jobs = config["n_jobs"],
                                           random_state = config["random_state"])
        
        # Quantiles to return (e.g., [0.05, 0.5, 0.95])
        self.quantiles = config["quantiles"]

    def fit(self, df: pd.DataFrame, trained_on: str):
        """
        Fit the model on prepared features/target.

        Steps:

            1) Call BaseForecastModel._prepare_training_data(df) -> (df_full, X, y, feature_columns)
            2) Cache feature_columns for later alignment in predict()
            3) Remember last training date (string) for metadata
            4) Recreate the RandomForestRegressor, casting numerics to int when needed
            5) Fit on (X, y)

        Parameters:

            df : pd.DataFrame
                Raw dataset containing DATE_COLUMN, TARGET_COLUMN, and any exogenous features.
            trained_on : str
                Optional metadata string (e.g., "combined_csv"), not used in training logic.
        """
        # Step 1: build full frame and design matrices via the base helper
        df_full, X, y, feature_columns = self._prepare_training_data(df)

        # Step 2: remember the exact feature column order used for training
        self.feature_columns = feature_columns

        # Step 3: record the last observed date as metadata (ISO string)
        self.trained_on = trained_on
        self.last_trained_date = df[DATE_COLUMN].max().strftime("%Y-%m-%d")

        # Step 4: instantiate a fresh forest with explicit int casts for robustness
        self.model = RandomForestRegressor(n_estimators = int(self.config["n_estimators"]),
                                           max_depth = self.config["max_depth"],
                                           min_samples_split = int(self.config["min_samples_split"]),
                                           min_samples_leaf = int(self.config["min_samples_leaf"]),
                                           n_jobs = int(self.config["n_jobs"]),
                                           random_state = int(self.config["random_state"]))
        
        # Step 5: fit the model
        self.model.fit(X, y)

    def _rf_quantiles(self, X_matrix: np.ndarray) -> dict:
        """
        Compute empirical quantiles across all trees for each row in X_matrix.

        Parameters:

            X_matrix : np.ndarray
                Feature matrix of shape (n_rows, n_features).

        Returns:

            dict[float, np.ndarray]
                Mapping from quantile (e.g., 0.05) to an array of predictions
                of shape (n_rows,). For each row, we aggregate predictions over
                all trees and take the quantile along axis = 0.
        """
        # Get per tree predictions -> shape (n_trees, n_rows)
        all_tree_predictions = np.stack([tree.predict(X_matrix) for tree in self.model.estimators_], axis = 0)

        # For each requested quantile, compute np.quantile across the tree axis
        return {quantiles: np.quantile(all_tree_predictions, quantiles, axis = 0) for quantiles in self.config["quantiles"]}

    def _feature_row_for_date(self, when: pd.Timestamp, last_known_row: pd.Series,
                              buffer: list[float], recent: list[float] | None) -> pd.DataFrame:
        """
        Construct a single row feature DataFrame matching self.feature_columns.

        Used for recursive (future) forecasting when no true observation exists for "when".

        Strategy:

            - Time features: computed freshly for "when"
            - Lag features:  derived from the rolling buffer of recent TARGET_COLUMN values
            - Rolling mean:  computed from "recent" if rolling_window is enabled
            - Exogenous features: copied from last_known_row as best effort

        Parameters:

            when : pd.Timestamp
                Target timestamp for which to build features.
            last_known_row : pd.Series
                The last row of features seen at training horizon (used for persistence).
            buffer : list[float]
                Tail values of the target series sufficient to compute all required lags.
            recent : list[float] | None
                Tail values for rolling mean calculation - None if rolling is disabled.

        Returns:

            pd.DataFrame
                Single-row DataFrame with columns exactly self.feature_columns.
        """
        # Start with the time/cyclical features for the target timestamp
        time_features = self._create_time_features(pd.Series([when]))
        row = time_features.copy()  # independent frame we will expand

        # Fill lag_ features from the buffer (buffer[-lag] is most recent)
        for lag in self.lags:
            row[f"lag_{lag}"] = buffer[-lag]

        # Rolling mean on the target if configured
        if self.rolling_window:
            row[f"roll_{self.rolling_window}"] = float(np.mean(recent)) if recent else np.nan

        ## Persist exogenous features (anything not in time/lag/roll) from last_known_row
        for column in self.feature_columns:
            if column in row.columns:
                continue  # already set (time/lag/roll)
            # Copy if present - if missing or NaN, backfill with 0.0 (neutral default)
            value = last_known_row.get(column, 0.0)
            row[column] = float(value) if pd.notna(value) else 0.0

        # Ensure column order matches training exactly
        row = row[self.feature_columns]
        return row

    def predict(self, df: pd.DataFrame, target_date: str) -> dict:
        """
        Predict lower/median/upper values for a requested target_date.

        Logic:

            - Rebuild features the same way during training.
            - If target_date is within the historical range (<= last_known),
            pick the exact row or closest previous row (in-sample prediction).
            - If target_date is in the future, forecast recursively day to day:
            use the model's median as the next day's target to advance lags/rolling.

        Parameters:

            df : pd.DataFrame
                Raw dataset containing DATE_COLUMN, TARGET_COLUMN, and exogenous features.
            target_date : str
                ISO date string (YYYY-MM-DD).

        Returns:

            dict
                {'model': 'QRF', 'date': 'YYYY-MM-DD', 'lower': float, 'median': float, 'upper': float}
                The last day's forecast if iterating forward - otherwise the in-sample result.
        """
        # Recompute full features to mirror training preparation exactly
        df_full, _, _, feature_columns = self._prepare_training_data(df)
        self.feature_columns = feature_columns
        dfh = df_full.copy()

        last_known = pd.to_datetime(dfh[DATE_COLUMN].max())
        target_dt = pd.to_datetime(target_date)

        # In-sample (use closest available row <= target_dt)
        if target_dt <= last_known:
            # Prefer the exact row - if missing, take the closest previous row
            row = dfh.loc[dfh[DATE_COLUMN] == target_dt]
            if row.empty:
                row = dfh.loc[dfh[DATE_COLUMN] <= target_dt].tail(1)
            if row.empty:
                # No data on/before the requested date
                raise ValueError(f"No data available on or before {target_dt.date()} for prediction.")

            # Extract the feature vector(s) for this row
            X_matrix = row[self.feature_columns].to_numpy()
            if X_matrix.shape[0] == 0:
                raise ValueError("Prepared feature row is empty after alignment; cannot predict.")

            # Compute quantiles from per tree distributions
            prediction = self._rf_quantiles(X_matrix)
            return {"model": "QRF",
                    "date": target_dt.strftime("%Y-%m-%d"),
                    "lower": float(prediction.get(0.05, [np.nan])[0]),
                    "median": float(prediction.get(0.5, [np.nan])[0]),
                    "upper": float(prediction.get(0.95, [np.nan])[0]),
            }

        # Future dates - recursive forecasting day to day
        # Build an initial buffer of recent target values to populate lag features
        series = dfh[TARGET_COLUMN].tolist()
        max_lag = max(self.lags) if self.lags else 1
        # If the history is shorter than max_lag, pad by repeating the last value
        buffer = series[-max_lag:] if len(series) >= max_lag else [series[-1]] * max_lag

        # Prepare "recent" window for rolling mean (if enabled)
        recent = None
        if self.rolling_window:
            window = int(self.rolling_window)
            recent = series[-window:] if len(series) >= window else series[-len(series):]

        # Remember the last known feature row so we can persist exogenous features
        last_known_row = dfh[self.feature_columns].iloc[-1]

        # Iterate forward one calendar day at a time until reaching target_dt
        current = last_known + timedelta(days = 1)
        final = None    # will hold the last day's forecast dict
        while current <= target_dt:
            # Build a single row feature frame for this day
            row = self._feature_row_for_date(current, last_known_row, buffer, recent)

            # Predict quantiles for the single row
            X_matrix = row.to_numpy()
            prediction = self._rf_quantiles(X_matrix)

            # Use the predicted median as the next "observed" target to advance buffers
            median_value = float(prediction.get(0.5, [np.nan])[0])

            # Update lag buffer with the new value - keep only the last max_lag
            buffer = (buffer + [median_value])[-max_lag:]

            # Update rolling window if enabled - keep last rolling_window values
            if self.rolling_window:
                recent = (recent + [median_value])[-int(self.rolling_window):] if recent else [median_value]

            # Record this day's forecast - overwritten until reaching target_dt
            final = {"model": "QRF",
                     "date": current.strftime("%Y-%m-%d"),
                     "lower": float(prediction.get(0.05, [np.nan])[0]),
                     "median": median_value,
                     "upper": float(prediction.get(0.95, [np.nan])[0]),
            }

            # Advance one day
            current += timedelta(days = 1)

        # Return the last forecast produced (i.e., for target_dt)
        return final

    def save(self, path: Path):
        """
        Save the trained model locally using joblib.

        Parameters:

            path : Path
                Destination filename (e.g., app/models/qrf.joblib).
        """
        joblib.dump(self, path)

    def load(self, path: Path):
        """
        Load a previously saved model and copy its state into "self".

        Parameters:

            path : Path
                Source filename that contains a joblib's QRFModel object.
        """
        loaded_model = joblib.load(path)
        # Adopt the loaded model's attributes (model, config, feature_columns, etc.)
        self.__dict__.update(loaded_model.__dict__)