"""
Predict route for the Opus Equi backend.

GET /predict/{model_name}/{prediction_date}

    - Returns a probabilistic forecast for the requested date using the selected model.
    - If data_path is omitted, the latest dataset is selected automatically:
    (prefers app/data/combined_data.csv, otherwise newest CSV in app/data/).

Error mapping (kept consistent with other routes):

    - 400: unsupported model
    - 404: dataset not found (no latest dataset or explicit data_path missing)
    - 422: invalid input/content (not CSV format, unreadable/empty CSV, validation errors)
    - 500: unexpected I/O or prediction failure
"""
from __future__ import annotations

import logging                      # logger
from datetime import date as Date   # FastAPI parses path parameter into a date - alias Date for clarity
from pathlib import Path            # safe filesystem paths
import pandas as pd                 # load CSVs into DataFrames for the model manager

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

router = APIRouter()                    # FastAPI router for this module - the apo includes it under /predict
logger = logging.getLogger("opus_equi") # uses the project’s central logger


@router.get("/{model_name}/{prediction_date}")
async def predict(model_name: str, prediction_date: Date,
                  data_path: str | None = Query(None, description = "Optional path to dataset CSV")):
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
        path = Path(data_path) # Path is safer than raw strings for filesystem operations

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

    # Run prediction via ModelManager
    try:
        # Convert date object back to ISO for the manager as models expect strings
        return manager.predict(model_name, df, prediction_date.isoformat())
    
    except FileNotFoundError:
        # The model artifact is missing (e.g., predict called before train or the file is removed)
        raise HTTPException(status_code = 404, detail = f"No trained {model_name} model found")
    
    except ValueError as ve:
        # Domain validation from manager/models
        raise HTTPException(status_code = 422, detail = str(ve))
    
    except Exception:
        # Any other unexpected error path — log it with stack
        logger.exception("Unexpected error during prediction.")
        raise HTTPException(status_code = 500, detail = "Internal server error")