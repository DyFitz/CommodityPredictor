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

    def predict(self, df: pd.DataFrame, target_date: str) -> dict:
        """
        Predict lower/median/upper values for a requested future date.

        Parameters:

            df : pd.DataFrame
                Raw dataset with at least DATE_COLUMN and TARGET_COLUMN plus exogenous features.
            target_date : str
                ISO date string (YYYY-MM-DD) to predict.

        Returns:

            dict
                For in sample: {"model": "QRF", "date": "...", "lower": None, "median": actual, "upper": None}.
                For future:    {"model": "QRF", "date": "...", "lower": q05, "median": q50, "upper": q95, "trajectory": [...]}.
        """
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
            return {"model": "QRF",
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
        trajectory: list[dict] = []   # collect all daily forecasts for downstream plotting

        while current <= target_dt:
            # Build a single engineered row for the future date using lag/rolling buffers
            row = self._feature_row_for_date(current, last_known_row, buffer, recent)

            # Convert to ndarray and get perctree predictions -> quantiles across trees
            X_matrix = row.to_numpy()
            prediction = self._rf_quantiles(X_matrix)

            # Use the model's median to advance buffers (recursive strategy)
            median_value = float(prediction.get(0.5, [np.nan])[0])

            # Slide lag buffer and rolling window forward by one day
            buffer = (buffer + [median_value])[-max_lag:]
            if self.rolling_window:
                recent = (recent + [median_value])[-int(self.rolling_window):] if recent else [median_value]

            # Daily result for this current date - capture canonical 5%/50%/95%
            day_result = {"model": "QRF",
                          "date": current.strftime("%Y-%m-%d"),
                          "lower": float(prediction.get(0.05, [np.nan])[0]),
                          "median": median_value,
                          "upper": float(prediction.get(0.95, [np.nan])[0])}
            
            trajectory.append(day_result)
            final = day_result

            current += timedelta(days = 1)

        # Return the last day's forecast (target_dt) and include the full future trajectory
        final_with_path = dict(final)
        final_with_path["trajectory"] = trajectory
        return final_with_path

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