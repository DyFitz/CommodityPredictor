"""
Quantile Random Forest (QRF) implementation for commodity price forecasting.

The original QRF implementation was available in scikit-garden but 
is now depreciated and incompatible with modern scikit-learn versions.
This implementation adapts scikit-learn's RandomForestRegressor to 
approximate QRF behavior by:

    1) Collecting predictions from all decision trees in the forest;
    2) Computing empirical quantiles (lower and upper bounds, in addition to the 
    median) from these distributions;
    3) Returning point predictions (median) and prediction intervals (upper and lower bounds).

Key Features:
    - Uses time-based features (day of the year, day of the week, sine/cosine cycles)
    to capture seasonal patterns;
    - Adds configurable lag features and rolling averages to incorporate temporal context;
    - Can forecast both historical dates (already in the dataset) and future dates
    using a recursive prediction approach;
    - Handles missing/invalid date values (sanitisation).

Additions in this Implementation:
    - errors = "coerce" when parsing dates to avoid crashes with invalid inputs;
    - Flexible handling of variable numbers of features from CSVs (in case one is
    missing or unnecessary for a particular forecast);
    - Quantile computation method _rf_quantiles for prediction intervals.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from datetime import timedelta

# Column names that are expected in the CSV
DATE_COL = "date"
TARGET_COL = "spot_price"

# Paths for data storage
APP_DIR   = Path(__file__).resolve().parents[1]
DATA_DIR  = APP_DIR / "data"
MODEL_DIR = Path(__file__).resolve().parent
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def _time_features(dts: pd.Series) -> pd.DataFrame:
    """
    Generate cyclical and ordinal time features from a datetime series.

    Args:
        dts (pd.Series): series of datetime values.

    Returns:
        pd.DataFrame: DataFrame containing ordinal, sine, and cosine date features.
    """
    d = pd.DataFrame(index=dts.index)
    d["date_ordinal"] = dts.map(lambda x: x.toordinal())    # date_ordinal converts dates to a continuous number (days since year 1)
    d["day_of_year"]  = dts.dt.dayofyear
    d["dow"]          = dts.dt.dayofweek

    # Sine and cosine transforms are used for cyclical features (e.g., day of year wraps around after Dec 31).
    # Without this the model might see Dec 31 and Jan 1 as far apart instead of next to each other.
    d["doy_sin"]      = np.sin(2*np.pi*d["day_of_year"]/365.25)
    d["doy_cos"]      = np.cos(2*np.pi*d["day_of_year"]/365.25)
    d["dow_sin"]      = np.sin(2*np.pi*d["dow"]/7)
    d["dow_cos"]      = np.cos(2*np.pi*d["dow"]/7)

    return d[["date_ordinal","doy_sin","doy_cos","dow_sin","dow_cos"]]

def _latest_csv(directory: Path) -> Path | None:
    """
    Retrieves the most recently modified CSV file in a given directory.
    This is necessary to ensure the combined dataset is used instead of
    individual datsets which are also stored in the same directory.

    Args:
        directory (Path): directory to search.

    Returns:
        Path | None: Path to the latest CSV or 'None' if none are found.
    """
    files = sorted(directory.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None

def _add_target_lags(df: pd.DataFrame, lags=(1,2,3), roll=7) -> pd.DataFrame:
    """
    Add lag features and an optional rolling mean to the target column.

    Args:
        - df (pd.DataFrame): DataFrame containing the target column;
        - lags (tuple): sequence of lag periods to add;
        - roll (int): rolling window size for mean calculation. Set 'None' to skip.

    Returns:
        - pd.DataFrame: DataFrame with lag and optional rolling features added.
    """
    for l in lags:
        df[f"lag_{l}"] = df[TARGET_COL].shift(l)
    if roll:
        df[f"roll_{roll}"] = df[TARGET_COL].rolling(roll).mean()
    return df

def _rf_quantiles(rf, X_nd: np.ndarray, q_low=0.05, q_high=0.95):
    """
    Instead of only predicting the average value, all predictions are
    gathered from each decision tree in the forest. The following is then computed:
        - median (central estimate);
        - lower quantile (e.g., 5% chance value is lower);
        - upper quantile (e.g., 95% chance value is lower).

    This mimics Quantile Regression Forest behaviour without scikit-garden (depreciated).

    Args:
        - rf (RandomForestRegressor): fitted RandomForest model;
        - X_nd (np.ndarray): feature matrix;
        - q_low (float): lower quantile (default 5%);
        - q_high (float): upper quantile (default 95%).

    Returns:
        - tuple: (mean_pred, lower_bound, upper_bound) arrays.
    """
    all_tree_preds = np.stack([t.predict(X_nd) for t in rf.estimators_], axis=0)
    mean_pred = all_tree_preds.mean(axis=0)
    lower = np.quantile(all_tree_preds, q_low, axis=0)
    upper = np.quantile(all_tree_preds, q_high, axis=0)
    return mean_pred, lower, upper

def train(csv_path: str | Path | None = None,
          lags: tuple[int, ...] = (1,2,3),
          roll: int = 7) -> dict:
    """
    Train a QRF model on the provided CSV data.

    Args:
        - csv_path (str | Path | None): path to training CSV. If 'None', use latest in data directory;
        - lags (tuple): lag periods to include;
        - roll (int): rolling average window size.

    Returns:
        - dict: bundle containing the trained model and metadata.
    """
    csv_file = Path(csv_path) if csv_path else _latest_csv(DATA_DIR)
    if not csv_file:
        raise FileNotFoundError(f"No CSVs found in {DATA_DIR}. Upload a file first.")

    df = pd.read_csv(csv_file)
    if DATE_COL not in df.columns or TARGET_COL not in df.columns:
        raise ValueError(f"CSV must contain '{DATE_COL}' and '{TARGET_COL}' columns.")

    # Sanitise date column and drop rows with invalid and/or missing values
    # errors = "coerce" turns invalid dates into NaT (missing value(s)) instead of crashing.
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, TARGET_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    # Generate features - lags capture short-term memory.
    # Rolling mean smooths short-term fluctuations to help the model detect trends.
    feats_time = _time_features(df[DATE_COL])
    df_full = pd.concat([df[[DATE_COL, TARGET_COL]], feats_time], axis=1)
    df_full = _add_target_lags(df_full, lags=lags, roll=roll).dropna().reset_index(drop=True)

    # feature_cols is the exact order of input features the model expects during prediction.
    # This is saved so predictions later use the same structure as training.
    feature_cols = list(feats_time.columns) + [f"lag_{l}" for l in lags]
    if roll:
        feature_cols += [f"roll_{roll}"]

    X = df_full[feature_cols].to_numpy()
    y = df_full[TARGET_COL].to_numpy()

    # Fit RandomForestRegressor
    rf = RandomForestRegressor(
        n_estimators=600,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X, y)

    # Model bundle returned
    bundle = {
        "model_type": "qrf_sklearn",
        "model": rf,
        "meta": {
            "feature_cols": feature_cols,
            "lags": list(lags),
            "roll": roll,
            "last_train_date": df[DATE_COL].max().strftime("%Y-%m-%d"),
            "trained_on": csv_file.name,
        }
    }
    return bundle

def predict(bundle: dict, date: str, data_path: str | Path | None = None) -> dict:
    """
    Predict spot price for a given date using the trained QRF model.
    The same CSV structure that was used in training, but if no path is provided, 
    the latest dataset in the data folder is used as a default.

    Args:
        - bundle (dict): model bundle from 'train';
        - date (str): target date in "YYYY-MM-DD" format;
        - data_path (str | Path | None): optional path to CSV for prediction.

    Returns:
        - dict: prediction dictionary with lower, median, upper bounds.

    Note:
        If the requested date is in the past or the present (and present in the CSV),
        then the function will return a prediction based on historical data. If the 
        requested date is in the future (not in the CSV), the function will roll 
        forward by each day using each prediction as the input for the next day's prediction.
    """

    # Check the model type matches what is expected
    if bundle.get("model_type") != "qrf_sklearn":
        raise ValueError(f"Unsupported model_type: {bundle.get('model_type')}")

    # Retrieve the trained RandomForestRegressor and metadata
    rf = bundle["model"]
    meta = bundle["meta"]
    feature_cols = meta["feature_cols"]
    lags = meta["lags"]
    roll = meta["roll"]

    # Find which dataset to use - if it's not provided, grab the latest from the data folder
    csv_file = Path(data_path) if data_path else _latest_csv(DATA_DIR)
    if not csv_file or not csv_file.exists():
        raise FileNotFoundError(f"No CSV provided/found. Looked in: {DATA_DIR}")

    df = pd.read_csv(csv_file)

    # Sanitise date column and drop bad rows
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, TARGET_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    feats = _time_features(df[DATE_COL])
    dfh = pd.concat([df[[DATE_COL, TARGET_COL]], feats], axis=1)

    # Add lag features: previous day prices, two days ago, three days ago, etc.
    for l in lags:
        dfh[f"lag_{l}"] = dfh[TARGET_COL].shift(l)

    # Add rolling mean feature if specified (captures short-term trends)
    if roll:
        dfh[f"roll_{roll}"] = dfh[TARGET_COL].rolling(roll).mean()
    dfh = dfh.dropna().reset_index(drop=True)   # Drop rows with missing values (due to lag/rolling creation)

    last_known = dfh[DATE_COL].max()
    target_dt = pd.to_datetime(date)

    # First case: if the requested date is already in the dataset, just predict from that row
    if target_dt <= last_known:
        row = dfh.loc[dfh[DATE_COL] == target_dt]
        X_nd = row[feature_cols].to_numpy()
        mean, low, up = _rf_quantiles(rf, X_nd)
        return {
            "model": "qrf",
            "date": target_dt.strftime("%Y-%m-%d"),
            "lower": round(float(low[0]), 2),
            "median": round(float(mean[0]), 2),
            "upper": round(float(up[0]), 2),
            "trained_on": meta.get("trained_on")
        }

    # Second case: forecast future dates recursively
    buffer = dfh[TARGET_COL].tolist()[-max(lags):]  # Keep track of the most recent actual or predicted prices for lags
    recent = dfh[TARGET_COL].tolist()[-roll:] if roll else None # Keep track of recent prices for rolling mean calculation

    cur = last_known + timedelta(days=1)
    final = None
    while cur <= target_dt:
        tf = _time_features(pd.Series([cur]))
        row = tf.copy()
        for l in lags:
            row[f"lag_{l}"] = buffer[-l]
        if roll:
            row[f"roll_{roll}"] = np.mean(recent)

        X_nd = row[feature_cols].to_numpy()
        mean, low, up = _rf_quantiles(rf, X_nd)  # Get quantile predictions
        median_val = float(mean[0]) # Central estimate

        buffer = (buffer + [median_val])[-max(lags):]
        if roll:
            recent = (recent + [median_val])[-roll:]

        # Store this prediction (overwrite each loop until the last date)
        final = {
            "model": "qrf",
            "date": cur.strftime("%Y-%m-%d"),
            "lower": round(float(low[0]), 2),
            "median": round(median_val, 2),
            "upper": round(float(up[0]), 2),
            "trained_on": meta.get("trained_on")
        }
        cur += timedelta(days=1)

    return final    # Return only the prediction for the final requested date