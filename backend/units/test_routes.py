"""
Unit tests for FastAPI API routes: upload, train, and predict.

These tests verify:
    - That CSV uploads succeed and return the expected response;
    - That the training endpoint works for the 'qrf' model;
    - That predictions can be generated from the trained model.

Note: The tests assume that tests/test_data.csv exists and is valid.
"""
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Ensure the backend root directory is in sys.path to import app
backend_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_root))

# Import FastAPI app
from app.app import app  # Entry point for the API

# Create a test client for making API requests
client = TestClient(app)

@pytest.fixture(scope="module")
def upload_csv():
    """
    Upload a CSV before running other tests.
    Ensures that the dataset exists for training and prediction.
    """
    csv_path = backend_root / "tests" / "test_data.csv"
    with open(csv_path, "rb") as f:
        response = client.post(
            "/upload/",
            files={"files": ("test_data.csv", f, "text/csv")},
        )
    return response

def test_upload_csv_success(upload_csv):
    """
    Upload returns 200, expected message, and creates files locally.
    """
    assert upload_csv.status_code == 200
    body = upload_csv.json()
    assert "message" in body
    msg = body["message"].lower()
    assert "uploaded" in msg and "combined" in msg
    assert "saved_files" in body and isinstance(body["saved_files"], list)
    assert len(body["saved_files"]) >= 1
    assert "combined" in body and isinstance(body["combined"], str)

    # Verify paths actually exist locally
    data_dir = backend_root / "app" / "data"
    for name in body["saved_files"]:
        assert (data_dir / name).exists(), f"Saved file missing: {name}"
    assert (data_dir / body["combined"]).exists(), f"Combined file missing: {body['combined']}"

def test_train_qrf_success():
    """
    Training endpoint works for the QRF model.
    """
    response = client.post("/train/?model_name=qrf")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["message"] == "trained"
    assert body["model"] == "qrf"
    assert body["path"].endswith(".joblib")

def test_predict_qrf_success():
    """
    Prediction endpoint returns valid quantile fields.
    """
    response = client.post("/predict/?model_name=qrf&date=2025-09-01")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("model") == "qrf"
    for k in ("lower", "median", "upper", "trained_on"):
        assert k in body