"""
Shared pytest fixtures and helpers for API tests.

- Adds backend root to sys.path so "from app.app import app" works when running
  pytest from the backend directory.
- Creates a TestClient bound to the FastAPI app (inside memory - no uvicorn needed).
- Provides a tiny CSV for uploads.
- Exposes API helpers as fixtures that return callables so tests never import
  from conftest.py directly.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Tuple, Callable
import io
import sys

import pytest
from fastapi.testclient import TestClient

import sys
import os

# Enable reduced model sizes during tests - used in ModelManager
os.environ.setdefault("TEST_MODE", "1")

# Make backend root importable
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Import the FastAPI app (runs inside memory via TestClient)
from app.app import app


@pytest.fixture(scope = "session")
def backend_root() -> Path:
    """Filesystem path to the backend root."""
    return BACKEND_ROOT

@pytest.fixture(scope = "session")
def client() -> TestClient:
    """A single TestClient for the whole test session."""
    return TestClient(app)

@pytest.fixture(scope = "module")
def tiny_csv_bytes() -> bytes:
    """
    Minimal dataset with all expected columns for model training.
    Covers 10 days of data with trivial increasing values.
    """
    csv_text = """date,spot_price,acreage,yield,soil_moisture,wti_oil
                  2025-01-01,100,200,50,0.2,70
                  2025-01-02,101,201,51,0.3,71
                  2025-01-03,102,202,52,0.4,72
                  2025-01-04,103,203,53,0.5,73
                  2025-01-05,104,204,54,0.6,74
                  2025-01-06,105,205,55,0.7,75
                  2025-01-07,106,206,56,0.8,76
                  2025-01-08,107,207,57,0.9,77
                  2025-01-09,108,208,58,1.0,78
                  2025-01-10,109,209,59,1.1,79
                """
    return csv_text.encode("utf-8")

@pytest.fixture(scope = "module")
def api_upload(client: TestClient) -> Callable[[Iterable[Tuple[str, bytes]]], any]:
    """
    Return a callable to POST /upload with a list of (filename, bytes).

    Example: resp = api_upload([("tiny.csv", tiny_csv_bytes)])
    """
    def _upload(files: Iterable[Tuple[str, bytes]]):
        multipart = []
        for name, data in files:
            multipart.append(("files", (name, io.BytesIO(data), "text/csv")))
        return client.post("/upload", files = multipart)
    return _upload

@pytest.fixture()
def api_train(client: TestClient) -> Callable[[str], any]:
    """Return a callable to POST /train/{model}."""
    def _train(model: str):
        return client.post(f"/train/{model}")
    return _train

@pytest.fixture()
def api_predict(client: TestClient) -> Callable[[str, str], any]:
    """Return a callable to GET /predict/{model}/{date}."""
    def _predict(model: str, date_iso: str):
        return client.get(f"/predict/{model}/{date_iso}")
    return _predict

@pytest.fixture(scope = "module")
def prepared_dataset(api_upload, tiny_csv_bytes: bytes, backend_root: Path):
    """
    One time dataset setup for training/predict tests.

    - Upload a single tiny CSV
    - Assert the combined file path exists
    """
    response = api_upload([("tiny.csv", tiny_csv_bytes)])
    assert response.status_code == 200, response.text
    body = response.json()

    # Response: {"saved_files": [...], "combined": "<path>"}
    assert isinstance(body.get("saved_files"), list) and len(body["saved_files"]) >= 1
    assert isinstance(body.get("combined"), str)

    combined_path = backend_root / body["combined"]
    assert combined_path.exists(), f"Combined dataset not found: {combined_path}"
    return body