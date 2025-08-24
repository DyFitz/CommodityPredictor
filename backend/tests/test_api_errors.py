"""
Representative negative path tests for the API.

Aims to avoid duplicating similar 4xx type error cases. These cover:
    - Unknown model -> 400
    - Invalid date format -> 422
    - Explicit missing dataset path (train) -> 404
    - Predict when no trained artifact exists -> 404
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path


def test_train_unknown_model_returns_400(api_train):
    response = api_train("does-not-exist")
    assert response.status_code == 400

def test_predict_invalid_date_returns_422(client):
    # FastAPI date parser rejects invalid path parameters
    response = client.get("/predict/qrf/not-a-date")
    assert response.status_code == 422

def test_train_explicit_missing_csv_returns_404(tmp_path: Path, client):
    # Point train at a CSV that does not exist
    missing = tmp_path / "missing.csv"
    response = client.post(f"/train/qrf?data_path={missing}")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()

def test_predict_without_trained_model_returns_404(backend_root: Path, client, prepared_dataset):
    """
    Ensure the artifact is absent, then call predict.
    We remove any existing model files to avoid cross test coupling.
    """
    _ = prepared_dataset  # ensure dataset upload ran

    # Cleanup across common layouts
    candidates = [backend_root / "app" / "models" / "qrf.joblib",
                  backend_root / "app" / "models" / "xgb.joblib",
                  backend_root / "models" / "qrf.joblib",
                  backend_root / "models" / "xgb.joblib"]
    
    for candidate in candidates:
        if candidate.exists():
            candidate.unlink()

    # With dataset present but no trained artifact - predict should a 404 error
    target = (date.today() + timedelta(days = 3)).isoformat()
    response = client.get(f"/predict/qrf/{target}")
    assert response.status_code == 404
    assert "no trained" in response.json()["detail"].lower()