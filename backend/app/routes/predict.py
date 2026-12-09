"""
Predict route for the Opus Equi backend.

GET /predict/{model_name}/{prediction_date}

- Returns a probabilistic forecast for the requested date using the selected model.
- Now can also return observed history from the CSV (no modelled history) when
  with_history=true (default).

Behavior:
- If prediction_date <= last CSV date:
    * Return the ACTUAL spot_price for that date (or closest previous row),
      with lower/upper set to None.
- If prediction_date > last CSV date:
    * Delegate to the manager/model and return lower/median/upper (5/50/95).

Query:
- with_history: bool (default True)
    * When true, response is:
        { "forecast": { ... }, "history": [ { "date": "...", "spot_price": ... }, ... ] }
    * When false, response is the legacy single-object forecast (backward compatible).

Error mapping kept consistent:
- 400: unsupported model
- 404: dataset not found (no latest dataset or explicit data_path missing)
- 422: invalid input/content (not CSV format, unreadable/empty CSV, validation errors)
- 500: unexpected I/O or prediction failure
"""
from __future__ import annotations

import logging                          # logger
from datetime import date as Date       # FastAPI parses path parameter into a date - alias Date for clarity
from pathlib import Path                # safe filesystem paths
import pandas as pd                     # load CSVs into DataFrames for the model manager

# APIRouter: define endpoints for this module
# HTTPException: map Python errors to HTTP status codes/messages
# Query: declare/validate optional query params (e.g., data_path)
from fastapi import APIRouter, HTTPException, Query

# EmptyDataError: raised when CSV file is completely empty
# ParserError: raised when CSV is malformed (uneven columns, bad delimiter, etc.)
from pandas.errors import EmptyDataError, ParserError

# manager is the process local ModelManager singleton that coordinates config,
# artifact loading, and delegates to the concrete model implementations.
from app.services.model_manager import manager

# DataLoader prefers app/data/combined_data.csv - otherwise it choses the newest *.csv file.
from app.utils.data_loader import DataLoader

# Shared column constants
from app.models.base_forecast_model import DATE_COLUMN, TARGET_COLUMN

router = APIRouter()                    # FastAPI router for this module - the apo includes it under /predict
logger = logging.getLogger("opus_equi") # uses the project’s central logger


def _build_history_payload(df: pd.DataFrame) -> list[dict]:
    """Return full observed history as [{date, spot_price}], sorted by date"""
    # only these two columns, drop missing prices, sort
    history = df[[DATE_COLUMN, TARGET_COLUMN]].dropna().copy()

    history[DATE_COLUMN] = pd.to_datetime(history[DATE_COLUMN], errors = "coerce")
    history = history.dropna(subset = [DATE_COLUMN]).sort_values(DATE_COLUMN)

    return [
        {
            "date": date.strftime("%Y-%m-%d"),
            "spot_price": float(price),
        }
        for date, price in zip(history[DATE_COLUMN], history[TARGET_COLUMN])
    ]

def _model_label(name: str) -> str:
    """Match existing model labels in responses without touching model code"""
    name = name.lower()
    if name == "qrf":
        return "QRF"
    if name == "xgb":
        return "XGBoostForecast"
    return name.upper()

@router.get("/{model_name}/{prediction_date}")
# Plain "def" (not "async def"): FastAPI runs it in a worker thread, so slow CSV parsing
# or model training no longer blocks every other request.
def predict(model_name: str, prediction_date: Date,
                  data_path: str | None = Query(None, description = "Optional path to dataset CSV"),
                  with_history: bool = Query(True, description = "Include observed CSV history in the response")):
    """
    Produce a probabilistic forecast (lower/median/upper) for prediction_date.

    Parameters:

        model_name : str
            Short key for the model implementation ("qrf", "xgb"). The manager
            exposes MODEL_REGISTRY - membership validated below.
        prediction_date : datetime.date
            Target forecast date. FastAPI converts a path string like "2025-09-01"
            into a date object or returns 422 on invalid input.
        data_path : str | None
            Optional filesystem path to a specific CSV to use instead of autodetecting
            the latest dataset. Must point to a .csv file if provided.

    Returns:

        dict
            JSON serialisable forecast result as produced by manager.predict(),
            typically including quantiles for the requested date.
    """
    model_name = model_name.lower() # normalise for registry lookup
    if model_name not in manager.MODEL_REGISTRY:
        # Keep routes thin - only HTTP semantics here as domain checks live in services/models
        raise HTTPException(status_code = 400, detail = f"Unsupported model: {model_name}")

    # Load dataset (explicit path or latest)
    if data_path:
        # Explicit - caller provides a direct path to a CSV
        path = Path(data_path)  # Path is safer than raw strings for filesystem operations

        # File must exist
        if not path.exists():
            raise HTTPException(status_code = 404, detail = f"Dataset not found: {path}")
        
        # Only .csv allowed
        if path.suffix.lower() != ".csv":
            raise HTTPException(status_code = 422, detail = f"Expected a .csv file: {path.name}")

        # Try to read the CSV - map common pandas issues to friendly HTTP errors
        try:
            df = pd.read_csv(path)
        except EmptyDataError:
            # An empty file raises EmptyDataError - align the message with df.empty case below
            raise HTTPException(status_code = 422, detail = "Dataset is empty (no rows).")
        except (ParserError, UnicodeDecodeError) as e:
            # ParserError: malformed CSV. UnicodeDecodeError: nontext/binary or wrong encoding
            logger.exception("Invalid/unsupported CSV content for explicit data_path.")
            raise HTTPException(status_code = 422, detail = f"Invalid CSV content: {e}")
        except Exception:
            # Any unexpected read error — log stack for diagnostics
            logger.exception("Unexpected error reading explicit data_path.")
            raise HTTPException(status_code = 500, detail = "Failed to read dataset")
        
    else:
        # Implicit - automatically select latest dataset via DataLoader
        df = DataLoader().load_latest_data()    # prefers combined_data.csv - else newest *.csv file
        if df is None:
            # Nothing to work with (no CSVs found at all)
            raise HTTPException(status_code = 404, detail = "No dataset found for prediction")

    # A CSV can exist but contain zero rows (or filter to empty)
    if df.empty:
        raise HTTPException(status_code = 422, detail = "Dataset is empty (no rows).")

    # Normalise date column to datetime for comparison and selection
    if DATE_COLUMN not in df.columns or TARGET_COLUMN not in df.columns:
        raise HTTPException(status_code = 422, detail = f"Dataset must include '{DATE_COLUMN}' and '{TARGET_COLUMN}' columns.")

    df = df.copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors = "coerce")
    df = df.dropna(subset = [DATE_COLUMN, TARGET_COLUMN]).sort_values(DATE_COLUMN)

    if df.empty:
        raise HTTPException(status_code = 422, detail = "Dataset has no valid date/spot_price rows after parsing.")

    last_known = pd.to_datetime(df[DATE_COLUMN].max())
    target_dt = pd.to_datetime(prediction_date)

    # In sample: return actual price (no intervals)
    if target_dt <= last_known:
        # exact row if present, else closest previous row
        row = df.loc[df[DATE_COLUMN] == target_dt]
        if row.empty:
            row = df.loc[df[DATE_COLUMN] <= target_dt].tail(1)
        if row.empty:
            raise HTTPException(status_code = 422, detail = f"No data available on or before {target_dt.date()} for in sample value.")

        actual = float(row[TARGET_COLUMN].iloc[0])
        forecast = {"model": _model_label(model_name),  # keep label style consistent with model outputs
                    "date": target_dt.strftime("%Y-%m-%d"),
                    "lower": None,    # intervals only for future
                    "median": actual, # actual observed value
                    "upper": None,
                    "in_sample": True}
        
    else:
        # Future: delegate to model for quantiles (0.05/0.5/0.95)
        try:
            forecast = manager.predict(model_name, df, target_dt.strftime("%Y-%m-%d"))
            # manager/model already returns {"model", "date", "lower", "median", "upper"}
            forecast["in_sample"] = False
        except FileNotFoundError:
            raise HTTPException(status_code = 404, detail = f"No trained {model_name} model found. Train it first, then predict.")
        except ValueError as ve:
            raise HTTPException(status_code = 422, detail = str(ve))
        except Exception:
            logger.exception("Unexpected error during prediction.")
            raise HTTPException(status_code = 500, detail = "Internal server error")

    if with_history:
        # Build the observed history (date, spot_price) from the cleaned/ordered df
        history = _build_history_payload(df)        # ascending by date
        payload = dict(forecast)                    # keep top level forecast fields (plus trajectory if present)
        payload["history"] = history

        # Compose a single chronological series for charting
        series = [
            {
                "date": hist["date"],
                "median": hist["spot_price"],
                "lower": None,                      # no intervals for in sample
                "upper": None,
                "in_sample": True,
            }
            for hist in history
        ]

        # Models attach a forward trajectory list when forecasting future dates
        trajectory = payload.get("trajectory") or forecast.get("trajectory")
        if isinstance(trajectory, list) and trajectory:
            # Assumes models generate forward daily in ascending order and start strictly after last history date
            series.extend(
                {
                    "date": traj["date"],
                    "median": traj["median"],
                    "lower": traj.get("lower"),
                    "upper": traj.get("upper"),
                    "in_sample": False,         # mark as forecasted
                }
                for traj in trajectory
            )

        # Attach concatenated time series for clients that want a single array to plot
        payload["series"] = series
        return payload

    # When with_history is false, return only the forecast object
    return forecast