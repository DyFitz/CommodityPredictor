"""
Predict route for the Opus Equi backend.

This module exposes a single POST endpoint (mounted by the app at the '/predict'
prefix) that returns a probabilistic forecast for a requested date using the
currently selected ML model.

Key features:
    - Model selection is explicit via the 'model_name' query parameter (e.g., 'qrf).
    This allows the front-end to choose among multiple registered models without
    changing code;
    - Input 'date' must be ISO format 'YYYY-MM-DD'. It's validated before being called
    into the model layer to fail fast with a 422 error if the format is wrong;
    - Optional 'data_path' points prediction to a specific CSV in 'app/data/'
    (otherwise the model will use the latest dataset). This keeps the route stateless
    and easy to test;
    - Errors are translated to HTTP responses:
        - 404 if the model name is unknown or required files are missing;
        - 422 for invalid input (e.g., bad date format);
        - 500 for unexpected exceptions.

Implementation notes:
    - The route delegates all ML details to the 'ModelManager' ('app.services.model_manager'),
    which keeps the API layer thin and focused on validation and error translation.
    - This design is modular and OOP friendly: new models register with the manager and
    become available via 'model_name' automatically, with the same train/predict API.
"""

# FastAPI route utilities:
# - APIRouter: defines this route in a modular file and mounts it in the app;
# - HTTPException: standardised way to return HTTP error responses (e.g., 404, 422, 500);
# - Query: declares and documents query parameters (validation + OpenAPI docs).
from fastapi import APIRouter, HTTPException, Query
from datetime import date as dt_date    # Validate the input date format using Python's stdlib
from app.services.model_manager import manager  # ModelManager orchestrates available models and their train/predict interfaces

# The router here is mounted by the application with a prefix in app.app
# e.g., app.include_router(router, prefix="/predict", tags=["Predict"])
router = APIRouter()

@router.post("/")
def predict(
    model_name: str = Query(..., description="e.g., qrf"),
    date: str = Query(..., description="YYYY-MM-DD"),
    data_path: str | None = Query(None, description="optional CSV path under app/data"),
):
    """
    Return a probabilistic price prediction for the requested date.

    This endpoint validates inputs, then delegates to the ModelManager, which calls the
    specific model's 'predict' implementation (e.g., the QRF model). The returned JSON
    typically includes lower/median/upper bounds along with the model name and dataset.

    Args:
        - model_name: the registered model identifier (e.g., "qrf");
        - date: the date to predict, as "YYYY-MM-DD";
        - data_path: optional CSV path relative to app/data/ to use for features.

    Returns:
        dict: a JSON-serialisable dictionary produced by the active model, usually:
              {
                "model": "qrf",
                "date": "YYYY-MM-DD",
                "lower": float,
                "median": float,
                "upper": float,
                "trained_on": "<dataset_filename>"
              }

    Raises:
        HTTPException with status codes:
            - 404 if the model isn't registered or a required file is missing;
            - 422 if the input date is not a valid ISO date;
            - 500 for any unexpected error from the underlying model layer.
    """
    # Ensure the requested model exists. This keeps the API surface stable even as
    # models are added/removed behind the scenes.
    if not manager.has_model(model_name):
        raise HTTPException(status_code=404, detail=f"No predictor registered for '{model_name}'")
        
    # Validate the date early so it fails fast with a helpful 422 instead of a deeper stack trace error
    try:
        _ = dt_date.fromisoformat(date) # raises ValueError if not ISO YYYY-MM-DD
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid date format. Use YYYY-MM-DD.")
    
    # Delegate the actual prediction to the model manager. Translate common
    # exceptions into appropriate HTTP responses for a cleaner API contract.
    try:
        result = manager.predict(model_name, date=date, data_path=data_path)
        return result
    except FileNotFoundError as e:
        # Common when the dataset or model file is missing or path is wrong.
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        # Catch all to avoid leaking internal traces to clients while still signaling failure.
        raise HTTPException(status_code=500, detail=str(e))