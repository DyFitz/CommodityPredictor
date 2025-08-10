"""
Train route for the Opus Equi backend.

This module exposes a POST endpoint (mounted under '/train' by the app) that
triggers model training for a given registered model name (e.g., `qrf`).
It optionally accepts a specific CSV path to use; otherwise, the model layer
will select the latest dataset available under app/data/.

Design goals:
    - Keep the API layer thin: validate inputs, translate errors, and delegate
    training to the service layer (ModelManager).
    - Make model selection explicit and modular: new models register once and
    are accessible via model_name without changing this route.
    - Return a concise JSON payload suitable for front-end consumption.
"""

# FastAPI route utilities:
# - APIRouter: defines this route in a modular file and mounts it in the app;
# - HTTPException: standardised way to return HTTP error responses (e.g., 404, 422, 500);
# - Query: declares and documents query parameters (validation + OpenAPI docs).
from fastapi import APIRouter, HTTPException, Query

# The ModelManager encapsulates available models (train/predict), keeps the API OOP friendly,
# and centralises registration of algorithms by name (e.g., "qrf").
from app.services.model_manager import manager

# Create a router instance; the application mounts it with a prefix and tags in app.app
router = APIRouter()

@router.post("/")
def train(
    model_name: str = Query(..., description="e.g., qrf"),
    data_path: str | None = Query(None, description="optional CSV path under app/data"),
):
    """
    Trigger training for a registered model and return where the model artifact was saved.

    Args:
        - model_name: the registered model identifier (e.g., "qrf");
        - data_path: optional CSV path relative to app/data/ to use for training.
        If None, the model layer will pick the most recent CSV.

    Returns:
        - dict: JSON payload with a training status message, the model name,
        and the filesystem path of the saved model artifact, e.g.:
        {
          "message": "trained",
          "model": "qrf",
          "path": "C:/.../app/models/qrf.joblib"
        }

    Raises:
        HTTPException:
            - 404 if no trainer is registered for the given model name;
            - 500 for any unexpected error raised by the training pipeline
            (e.g., missing/invalid data, I/O issues).
    """
    # Fail fast if the model name isn't registered; keeps the contract explicit for clients
    if not manager.has_model(model_name):
        raise HTTPException(status_code=404, detail=f"No trainer registered for '{model_name}'")
    try:
        # Delegate to the service layer (OOP boundary): this returns the saved path
        out_path = manager.train(model_name, csv_path=data_path)

        # Keep the response minimal and front-end friendly
        return {"message": "trained", "model": model_name, "path": str(out_path)}
    
    except Exception as e:
        # Translate unexpected errors into a generic 500 to avoid leaking internal data.
        raise HTTPException(status_code=500, detail=str(e))