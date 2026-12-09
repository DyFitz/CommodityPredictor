"""
Train route for the Opus Equi backend.

POST /train/{model_name}

    - Trains the requested model on a CSV dataset.
    - If data_path is omitted, the loader picks the latest dataset
    (prefers app/data/combined_data.csv, otherwise newest CSV in app/data/).

Error mapping (kept consistent with other routes):

    - 400: unsupported model
    - 404: dataset not found (no latest dataset; or explicit data_path missing)
    - 422: invalid input/content (non-CSV, unreadable/empty CSV, config validation)
    - 500: unexpected I/O or training failure
"""
from __future__ import annotations

import logging              # logger
from pathlib import Path    # safe filesystem paths
import pandas as pd         # load CSVs into DataFrames for the model manager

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

router = APIRouter()                    # FastAPI router for this module - the apo includes it under /train
logger = logging.getLogger("opus_equi") # uses the project’s central logger


@router.post("/{model_name}")
# Plain "def" (not "async def"): FastAPI runs it in a worker thread, so slow CSV parsing
# or model training no longer blocks every other request.
def train(model_name: str, data_path: str | None = Query(None, description = "Optional path to dataset CSV")):
    """
    Train a model using a CSV dataset and save its artifact.

    Parameters:

        model_name : str
            Short key for the model implementation ("qrf", "xgb"). It's normalised
            to lowercase and membership is confirmed with the manager's registry.
        data_path : str | None
            Optional filesystem path to a specific CSV. If omitted, the route will
            automatically select the latest dataset via DataLoader.

    Returns:

        dict
            JSON serialisable training summary as produced by manager.train():
            (e.g., {'status': 'success', 'model': 'qrf', 'saved_to': 'app/models/qrf.joblib'}).
    """
    model_name = model_name.lower() # normalise for registry lookup
    if model_name not in manager.MODEL_REGISTRY:
        # Keep the route thin - only HTTP semantics here as domain checks live in services/models
        raise HTTPException(status_code = 400, detail = f"Unsupported model: {model_name}")

    # Load dataset (explicit path or latest)
    if data_path:
        # Explicit - caller provides a direct path to a CSV
        path = Path(data_path)

        # File must exist
        if not path.exists():
            raise HTTPException(status_code = 404, detail = f"Dataset not found: {path}")
        
        # Only .csv allowed (extension check)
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
        df = DataLoader().load_latest_data()    # prefers combined_data.csv, else newest *.csv file
        if df is None:
            # Nothing to train on (no CSVs found at all)
            raise HTTPException(status_code = 404, detail = "No dataset found for training")

    # A CSV can exist but contain zero rows (or filter to empty)
    if df.empty:
        raise HTTPException(status_code = 422, detail = "Dataset is empty (no rows).")

    # Train model (delegate to ModelManager)
    try:
        # The manager handles config lookup, model construction, fitting,
        # and artifact persistence - returning a small summary dictionary.
        result = manager.train(model_name, df)
        return result
    except ValueError as ve:
        # Domain/config validation surfaced by manager/models (e.g., required keys missing)
        logger.exception("Validation/config error during training.")
        raise HTTPException(status_code = 422, detail = str(ve))
    except Exception:
        # Any other unexpected error path — log it with stack
        logger.exception("Unexpected error during training.")
        raise HTTPException(status_code = 500, detail = "Internal server error")