"""
BaseForecastModel - abstract base class for all forecasting models.

Responsibilities:

    - Define a common interface (fit, predict, save, load) so concrete
    models (e.g., QRF/XGB) can be swapped without changing callers.
    - Provide shared feature engineering helpers:
        - Time features (cyclical day of year and day of week).
        - Lag features on the target.
        - Rolling window average on the target (optional).
    - Prepare data consistently for training/prediction across all models.

Contract:

    - All hyperparameters required by the base class (lags, rolling_window)
    must be provided via the JSON config dict passed to the model constructor.
    - The data must include:
        - a date column
        - a target column defaulted to "spot_price"
"""
from __future__ import annotations

from abc import ABC, abstractmethod     # to define abstract base class and abstract methods
from pathlib import Path                # filesystem safe paths for saving/loading artifacts
import pandas as pd                     # tabular data handling (CSV to DataFrame)
import numpy as np                      # vectorised math (sine/cosine features, arrays)
import logging                          # logger

logger = logging.getLogger("opus_equi")  # uses the project’s central logger

# Standard column names used across the system
DATE_COLUMN = "date"            # required date column used for sorting and time features
TARGET_COLUMN = "spot_price"    # default target variable name used by models

# Longest forecast allowed beyond the last observed date. Forecasts step one row at a time,
# so a far-off date would run thousands of model calls and freeze the backend.
MAX_HORIZON_DAYS = 366


class BaseForecastModel(ABC):
    """
    Abstract base class for forecasting models.

    Implementations must:
      - Accept a configuration dictionary in __init__ (which includes lags and rolling_window)
      - Implement fit, predict, save, and load.

    This class centralises the feature engineering so all models train/predict
    over an identical feature space given the same configuration.
    """
    def __init__(self, config: dict):
        """
        Parameters:

        config : dict
            Dict of hyperparameters read by the ModelManager from models.json.
            Required keys for the base class:
            - lags : list[int]
            - rolling_window : int | 0 / None (no rolling)
        """
        # Enforce required keys from JSON at construction time so misconfigurations fail early
        if "lags" not in config or "rolling_window" not in config:
            raise ValueError(f"Config missing required keys for {self.__class__.__name__}: "
                             f"lags = {config.get('lags')}, rolling_window = {config.get('rolling_window')}")

        # Store base hyperparameters used by helper methods below
        self.lags = list(config["lags"])    # ensure list copy (in case a tuple/iterator passed)
        self.rolling_window = config["rolling_window"]

        # Keep the entire config around so child models can access model specific keys
        self.config = config

        # Populated by fit(...) implementations for transparency/metadata.
        self.feature_columns: list[str] = []
        self.last_trained_date: str | None = None

        # True when the training data has no weekend rows, so forecasts step by business day
        self.business_days: bool = False

        # Per-horizon band offsets measured on past data (see app/models/calibration.py).
        # None means the model's own quantiles are used for the band.
        self.calibration: dict | None = None

    # Abstract interface — concrete models must implement these methods
    @abstractmethod
    def fit(self, df: pd.DataFrame, trained_on: str) -> None: 
        """Train the model on df. Implementations should set metadata (e.g., last_trained_date)."""
        ...

    @abstractmethod
    def predict(self, df: pd.DataFrame, horizon: int = 0) -> dict: 
        """Produce quantile predictions. Exact output schema defined by the concrete model."""
        ...

    @abstractmethod
    def save(self, path: Path) -> None: 
        """Persist the trained model to local storage (e.g., joblib)."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None: 
        """Load a previously trained model artifact from joblib."""
        ...

    # Shared helpers for fitting and forecasting
    def _predict_rows(self, X_matrix: np.ndarray) -> dict:
        """Predict every configured quantile for each row: {quantile: array of shape (n_rows,)}."""
        raise NotImplementedError

    @staticmethod
    def _three_quantiles(predictions: dict) -> tuple:
        """Pick the predictions closest to the 5%, 50% and 95% quantiles from {quantile: values}."""
        keys = list(predictions)
        pick = lambda target: predictions[min(keys, key = lambda q: abs(float(q) - target))]
        return pick(0.05), pick(0.5), pick(0.95)

    def _band(self, step: int, median: float, lower: float, upper: float) -> tuple[float, float]:
        """
        Final band for forecast step "step" (1 = first forecast day): the calibrated band when
        calibration is available, otherwise the model's own 5% and 95% quantiles.
        """
        calibration = getattr(self, "calibration", None)   # getattr: models saved before calibration existed
        if not calibration:
            return lower, upper
        from .calibration import calibrated_band
        return calibrated_band(calibration, step, median)

    def _record_frequency(self, dates: pd.Series) -> None:
        """
        Remember whether the training data is business-day or calendar-day data.

        Lags count rows, so forecasts must step the way the data does: one business day
        for weekday-only data (e.g., exchange prices), one calendar day otherwise.
        """
        dates = pd.to_datetime(dates, errors = "coerce").dropna()
        self.business_days = bool(len(dates)) and not (dates.dt.day_of_week >= 5).any()

    def _next_step(self, when: pd.Timestamp) -> pd.Timestamp:
        """Return the next forecast date after "when", following the training data's frequency."""
        if getattr(self, "business_days", False):   # getattr: models saved before this field existed
            return when + pd.offsets.BDay(1)
        return when + pd.Timedelta(days = 1)

    @staticmethod
    def _check_horizon(last_known: pd.Timestamp, target: pd.Timestamp) -> None:
        """Refuse target dates too far beyond the data (see MAX_HORIZON_DAYS)."""
        if (target - last_known).days > MAX_HORIZON_DAYS:
            limit = (last_known + pd.Timedelta(days = MAX_HORIZON_DAYS)).strftime("%Y-%m-%d")
            raise ValueError(f"Target date {target.date()} is too far ahead. The data ends on {last_known.date()}, "
                             f"so the latest date that can be forecast is {limit}.")

    def _check_feature_columns(self, feature_columns: list[str]) -> None:
        """
        Make sure the data has exactly the features the model was trained on.

        The trained column order is kept (rows are built in that order), so a different
        column order in the CSV is fine. Missing or extra columns are an error, because the
        model would otherwise be fed values in the wrong places.
        """
        missing = [column for column in self.feature_columns if column not in feature_columns]
        extra = [column for column in feature_columns if column not in self.feature_columns]
        if missing or extra:
            raise ValueError("The dataset's columns differ from the ones this model was trained on "
                             f"(missing: {missing or 'none'}; new: {extra or 'none'}). "
                             "Retrain the model on the current dataset.")

    @staticmethod
    def _ordered_interval(lower: float, median: float, upper: float) -> tuple[float, float, float]:
        """
        Return (lower, median, upper) sorted so lower <= median <= upper.

        Separately fitted quantiles can occasionally cross. A missing quantile is an error
        rather than a silent NaN in the response.
        """
        values = [lower, median, upper]
        if any(value is None or not np.isfinite(value) for value in values):
            raise ValueError("The model did not return all three quantiles (5%, 50%, 95%). "
                             "Check that models.json lists quantiles 0.05, 0.5 and 0.95.")
        low, mid, high = sorted(float(value) for value in values)
        return low, mid, high

    # Shared feature engineering helpers
    def _create_time_features(self, dates: pd.Series) -> pd.DataFrame:
        """
        Generate cyclical/calendar features from a date series.

        Features:

            - date_ordinal : absolute day number (monotonic)
            - day_of_year  : 1... 365/366
            - day_of_week  : 0... 6 (Monday = 0)
            - doy_sin/cos  : cyclical encoding of day-of-year (seasonality)
            - dow_sin/cos  : cyclical encoding of day-of-week (weekly seasonality)

        Returns:

        - pd.DataFrame
            - Index aligned feature frame ready to be concatenated with other features.
        """
        date = pd.DataFrame(index = dates.index)            # preserve index alignment
        dates = pd.to_datetime(dates, errors = "coerce")    # robust datetime conversion (NaT if error)

        # Calendar encodings
        date["date_ordinal"] = dates.map(lambda day: day.toordinal())   # absolute day count
        date["day_of_year"] = dates.dt.day_of_year                      # 1... 365/366
        date["day_of_week"] = dates.dt.day_of_week                      # 0... 6 (Monday = 0)

        # Cyclical encodings capture periodicity without discontinuity at year/week boundaries
        date["doy_sin"] = np.sin(2 * np.pi * date["day_of_year"] / 365.25)
        date["doy_cos"] = np.cos(2 * np.pi * date["day_of_year"] / 365.25)
        date["dow_sin"] = np.sin(2 * np.pi * date["day_of_week"] / 7)
        date["dow_cos"] = np.cos(2 * np.pi * date["day_of_week"] / 7)

        return date

    def _add_lagged_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add lagged versions of the target and (optionally) a rolling mean.

        Behaviour:

            - For each lag in self.lags, create column lag_{l} = TARGET_COL shifted by the lag.
            - If self.rolling_window is exists, create roll_{window} = rolling mean of TARGET_COLUMN.

        Also:

            - Shifts introduce NaNs at the start, later rows are dropped lacking required the lags.
            - Rolling mean also produces NaNs for the first "window - 1" rows.
        """
        for lag in self.lags:
            df[f"lag_{lag}"] = df[TARGET_COLUMN].shift(lag)    # shift target by "lag" rows

        if self.rolling_window:
            # shift(1): the mean of the previous "window" prices, excluding the price being
            # predicted. Without the shift the feature contained the answer during training,
            # while forecasts (which cannot know it) built it from earlier prices only.
            df[f"roll_{self.rolling_window}"] = df[TARGET_COLUMN].shift(1).rolling(self.rolling_window).mean()

        return df

    def _prepare_training_data(self, df: pd.DataFrame, target: str = "spot_price"
                              ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
        """
        Prepare matrices for training in a consistent way across models.

        Steps:

            1) Coerce DATE_COLUMN to datetime, drop rows with missing date/target, sort by date;
            2) Create calendar/cyclical time features aligned to rows;
            3) Collect nontarget numeric columns as candidate features - forward fill gaps;
            4) Concatenate [date, target] + time features + numeric features into df_full;
            5) Rename target to TARGET_COLUMN and add lag/rolling features on the target;
            6) Forward fill nonrequired features after lag alignment;
            7) Drop rows missing any required fields (target + lags + rolling if configured);
            8) Build X (np.ndarray), y (np.ndarray), and the list of feature_columns.

        Returns:

            - tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]
                df_full, X (features), y (target), feature_columns

        """
        # Step 1: basic coercion/cleanup of date and target
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors = "coerce")    # enforce datetime
        before = len(df)

        # Keep only rows that actually have date and target; sort chronologically
        df = (df.dropna(subset = [DATE_COLUMN, target]).sort_values(DATE_COLUMN).reset_index(drop = True))
        after = len(df)

        # Logging to help debug data trimming
        logger.info(f"Rows before dropna(date,target): {before}, after: {after}")

        # Step 2: time features on the cleaned/ordered dates
        time_features = self._create_time_features(df[DATE_COLUMN])

        # Step 3: nontarget numeric features (forward filled)
        # Drop date + target; keep all other columns as candidate numeric features
        numeric_features = df.drop(columns = [DATE_COLUMN, target])
        if not numeric_features.empty:
            # Forward fill only here to smooth gaps arising from outer joins
            numeric_features = numeric_features.ffill()

        # Step 4: assemble the base frame (date/target + engineered/other features)
        df_full = pd.concat([df[[DATE_COLUMN, target]], time_features, numeric_features], axis = 1)

        # Step 5: add lags/rolling on the target
        df_full = self._add_lagged_targets(df_full.rename(columns = {target: TARGET_COLUMN}))

        # Step 6: define which fields are required (must be non null)
        required = [TARGET_COLUMN] + [f"lag_{lag}" for lag in self.lags]
        if self.rolling_window:
            required.append(f"roll_{self.rolling_window}")

        # Forward fill non required feature columns again after lag alignment,
        # as shifting introduced NaNs in earlier rows.
        feature_columns_base = list(time_features.columns) + list(numeric_features.columns)
        if feature_columns_base:
            df_full[feature_columns_base] = df_full[feature_columns_base].ffill()

        # Step 7: drop rows missing any required fields (target/lag/roll)
        pre_length = len(df_full)
        df_full = df_full.dropna(subset = required).reset_index(drop = True)
        logger.info(f"After enforcing required (target+lags+roll), rows={len(df_full)}; "
                    f"dropped={pre_length - len(df_full)} (lags={self.lags}, rolling={self.rolling_window})")

        if df_full.empty:
            # No usable rows remain; advise how to proceed (short history vs large lags)
            raise ValueError(
                f"No valid rows remain after lag={self.lags} and rolling_window={self.rolling_window}. "
                f"Consider reducing these in models.json or supply longer target history."
            )

        # Step 8: finalise feature set and produce X, y
        feature_columns = (list(time_features.columns)
                        + list(numeric_features.columns)
                        + [f"lag_{lag}" for lag in self.lags])
        
        if self.rolling_window:
            feature_columns += [f"roll_{self.rolling_window}"]

        # Convert to contiguous numpy arrays for fast model fitting
        X = df_full[feature_columns].to_numpy()
        y = df_full[TARGET_COLUMN].to_numpy()

        return df_full, X, y, feature_columns
    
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