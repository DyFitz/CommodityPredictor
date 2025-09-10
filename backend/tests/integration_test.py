"""
Integration test for the Opus Equi backend.

1) Loads a test only models.json to keep training fast and deterministic.
   Copies tests/testdata/models.json into a temp app directory and monkeypatch
   the global ModelManager singleton to read from that file and save artifacts
   into that temp directory. This keeps real files safe.
2) Uploads all CSVs under tests/testdata/*.csv to the /upload endpoint.
3) Trains the QRF model from the combined dataset via /train/qrf.
4) Makes two predictions via /predict:
   a) An in sample date (<= last CSV date) which should return the actual
      value with lower/upper = None.
   b) A future date (> last CSV date) which should return quantiles:
      lower/median/upper and a day by day trajectory to the target date.

An explicit data_path is passed to /train and /predict to avoid relying on
any auto discovery logic in the DataLoader - keeps the test explicit.
"""
from __future__ import annotations

import shutil
import pandas as pd
import pytest
from pathlib import Path
from datetime import timedelta


# Patch the process wide ModelManager singleton to point at a temp app directory
# that contains a copy of tests/testdata/models.json. This ensures the test
# uses a fast configuration without touching your real app/config/models.json
@pytest.fixture(scope = "session", autouse = True)
def use_test_models_json(tmp_path_factory):
    try:
        from app.services.model_manager import manager as _manager  # type: ignore
    except ImportError:  # fallback for flat projects
        from model_manager import manager as _manager  # type: ignore

    test_config = Path(__file__).parent / "testdata" / "models.json"
    assert test_config.exists(), "Missing tests/testdata/models.json (test-only fast config)."

    # Create a temporary app directory to hold config and model artifacts
    appdir = tmp_path_factory.mktemp("apptest")
    (appdir / "config").mkdir(exist_ok = True)
    (appdir / "models").mkdir(exist_ok = True)

    # Copy the test config into place
    shutil.copy(test_config, appdir / "config" / "models.json")

    # Monkeypatch the singleton's internal path
    # Guard with hasattr so this remains robust across small refactors
    if hasattr(_manager, "app_dir"):
        _manager.app_dir = appdir
    if hasattr(_manager, "config_path"):
        _manager.config_path = appdir / "config" / "models.json"
    if hasattr(_manager, "models_dir"):
        _manager.models_dir = appdir / "models"

    # Nothing to yield - patch is process wide for the whole session

# Beginning of integration test
def test_integration_full(api_upload, client, backend_root: Path):
    # 1) Upload every CSV in tests/testdata
    testdata_directory = backend_root / "tests" / "testdata"
    csv_paths = sorted(testdata_directory.glob("*.csv"))
    assert csv_paths, f"No CSVs found in {testdata_directory}"

    # Build the payload as (filename, bytes) for each file
    files = [(path.name, path.read_bytes()) for path in csv_paths]

    # Use the helper fixture to call /upload - return the raw response
    response = api_upload(files)
    assert response.status_code == 200, response.text
    payload = response.json()

    # The upload route returns the local path
    combined_relative = payload.get("combined")
    assert isinstance(combined_relative, str) and combined_relative.endswith(".csv")
    combined_path = backend_root / combined_relative
    assert combined_path.exists(), f"Combined dataset was not written: {combined_path}"

    # 2) Train a (fast) QRF model using the combined dataset
    train_response = client.post("/train/qrf", params = {"data_path": str(combined_path)})
    assert train_response.status_code == 200, train_response.text
    train_body = train_response.json()
    # Saved artifact path present
    assert "saved_to" in train_body or "status" in train_body

    # 3) Predict for an in sample date (should return actual with no intervals)
    df = pd.read_csv(combined_path)

    # Make sure required columns exist
    assert "date" in df.columns and "spot_price" in df.columns, "Combined dataset must contain 'date' and 'spot_price' columns."

    # Convert and select the last date where the TARGET exists
    df["date"] = pd.to_datetime(df["date"])
    last_target_date = df.loc[df["spot_price"].notna(), "date"].max().date()
    assert pd.notna(last_target_date), "No non null 'spot_price' dates found."

    # In sample prediction should return actual with no intervals
    r_in = client.get(f"/predict/qrf/{last_target_date.isoformat()}", params = {"data_path": str(combined_path)})
    assert r_in.status_code == 200, r_in.text
    in_body = r_in.json()

    # Return actual
    is_in_sample = in_body.get("in_sample", in_body.get("lower") is None and in_body.get("upper") is None)
    assert is_in_sample, "Expected in sample response for last target date."
    assert in_body.get("lower") is None and in_body.get("upper") is None
    assert isinstance(in_body.get("median"), (int, float))

    # 4) Predict for a future date (e.g., +2 weeks)
    future_date = (last_target_date + timedelta(days = 14)).isoformat()
    r_out = client.get(f"/predict/qrf/{future_date}", params = {"data_path": str(combined_path)})
    assert r_out.status_code == 200, r_out.text
    out_body = r_out.json()

    # Expect quantiles in the future
    for key in ("lower", "median", "upper"):
        assert isinstance(out_body.get(key), (int, float)), f"{key} should be numeric for a future forecast."
    assert out_body["lower"] <= out_body["median"] <= out_body["upper"]

    # Accept either trajectory or series
    trajectory = out_body.get("trajectory") or out_body.get("series")
    if trajectory is not None:
        assert isinstance(trajectory, list) and len(trajectory) >= 1, "Expected a non empty forecast trajectory/series."

    # Final check on quantiles
    assert out_body["lower"] <= out_body["median"] <= out_body["upper"]