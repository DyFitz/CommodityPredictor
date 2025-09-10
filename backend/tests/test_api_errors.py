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


def test_train_unknown_model(api_train):
    # Should return a 400
    response = api_train("does-not-exist")
    assert response.status_code == 400

def test_predict_invalid_date_returns(client):
    # FastAPI date parser rejects invalid path parameters
    response = client.get("/predict/qrf/not-a-date")
    assert response.status_code == 422

def test_train_explicit_missing_csv(tmp_path: Path, client):
    # Point train at a CSV that does not exist
    missing = tmp_path / "missing.csv"
    response = client.post(f"/train/qrf?data_path={missing}")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()

def test_predict_without_trained_model(backend_root, client, prepared_dataset, tmp_path, monkeypatch):
    """
    Ensure no trained artifact is discoverable, then call predict.
    Redirect the manager's models_dir to an empty temp dir so the API
    must respond 404 instead of accidentally finding a stale file.
    """
    _ = prepared_dataset    # make sure combined_data.csv exists
    __ = backend_root       # similar

    # Redirect artifacts folder to an empty temp location
    try:
        from app.services.model_manager import manager  # type: ignore
    except ImportError:
        from model_manager import manager  # type: ignore

    monkeypatch.setattr(manager, "models_dir", tmp_path, raising = False)

    # Nothing exists there
    assert not (tmp_path / "qrf.joblib").exists()

    # With dataset present but no trained artifact the predict should return 404
    target = (date.today() + timedelta(days = 3)).isoformat()
    response = client.get(f"/predict/qrf/{target}")
    assert response.status_code == 404
    assert "no trained" in response.json()["detail"].lower()