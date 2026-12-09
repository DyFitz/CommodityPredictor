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

import pytest
import io
import sys
import os
import shutil
import tempfile
import pandas as pd
import numpy as np
from datetime import date, timedelta
from typing import Iterable
from pathlib import Path

from fastapi.testclient import TestClient

# Enable reduced model sizes during tests - used in ModelManager
os.environ.setdefault("TEST_MODE", "1")

# Send every file the tests write (uploads, combined CSVs, trained models) to a
# throwaway folder, so a test run never touches the real app/data or app/models.
# Must be set before the app is imported, because the model manager reads it then.
_TEST_ROOT = Path(tempfile.mkdtemp(prefix = "commodity_predictor_tests_"))
os.environ["COMMODITY_PREDICTOR_DATA_DIR"] = str(_TEST_ROOT / "data")
os.environ["COMMODITY_PREDICTOR_MODELS_DIR"] = str(_TEST_ROOT / "models")

# Fixed last date for the synthetic dataset, so results never depend on today's date
DATA_END = date(2025, 6, 30)

# Make backend root importable
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Import the FastAPI app (runs inside memory via TestClient)
from app.app import app


def pytest_sessionfinish(session, exitstatus):
    """Delete the throwaway folder once the whole test run has finished."""
    shutil.rmtree(_TEST_ROOT, ignore_errors = True)

@pytest.fixture(scope = "session")
def data_end() -> date:
    """Last date in the synthetic dataset; tests build future dates from it."""
    return DATA_END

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
    Synthetic dataset long enough for large lags/rolling in models.json.
    """
    end = DATA_END
    start = end - timedelta(days = 500)
    dates = pd.date_range(start, end, freq = "D")

    # simple trend + mild seasonality; keep it deterministic
    base = np.linspace(100, 200, len(dates))
    season = 10 * np.sin(2 * np.pi * dates.day_of_year / 365.25)
    spot = base + season

    df = pd.DataFrame({"date": dates.date,
                       "spot_price": np.round(spot, 2),
                       "acreage": 200 + (np.arange(len(dates)) % 50),
                       "yield": 50 + (np.arange(len(dates)) % 30),
                       "soil_moisture": 0.2 + 0.01 * (np.arange(len(dates)) % 50),
                       "wti_oil": 70 + (np.arange(len(dates)) % 20)})
    return df.to_csv(index = False).encode("utf-8")

@pytest.fixture(scope = "module")
def api_upload(client: TestClient) -> callable[[Iterable[tuple[str, bytes]]], any]:
    """
    Return a callable to POST /upload with a list of (filename, bytes).

    Example: resp = api_upload([("tiny.csv", tiny_csv_bytes)])
    """
    def _upload(files: Iterable[tuple[str, bytes]]):
        multipart = []
        for name, data in files:
            multipart.append(("files", (name, io.BytesIO(data), "text/csv")))
        return client.post("/upload", files = multipart)
    return _upload

@pytest.fixture()
def api_train(client: TestClient) -> callable[[str], any]:
    """Return a callable to POST /train/{model}."""
    def _train(model: str):
        return client.post(f"/train/{model}")
    return _train

@pytest.fixture()
def api_predict(client: TestClient) -> callable[[str, str], any]:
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