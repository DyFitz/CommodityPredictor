"""
Upload endpoint tests (minimal).

- One happy path: uploading a single CSV returns 200 and produces the combined dataset file.
- One validation error: a CSV missing the required date column returns 422.
"""
from __future__ import annotations
from pathlib import Path
from typing import List
import io
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Shape of the JSON body returned by /upload on success."""
    saved_files: List[str] = Field(..., description = "Unique filenames saved")
    combined: str = Field(..., description = "Path to latest combined CSV")

def test_upload_single_csv(api_upload, tiny_csv_bytes, backend_root: Path):
    """"Happy path: upload a tiny CSV and assert the combined file exists locally."""
    response = api_upload([("tiny.csv", tiny_csv_bytes)])
    assert response.status_code == 200, response.text

    data = UploadResponse(**response.json())
    combined_path = backend_root / data.combined

    assert combined_path.exists(), f"Combined dataset not found: {combined_path}"

def test_upload_invalid_missing_date(client):
    """Error path: uploading a CSV without a date column should return 422 (validation error)."""
    bad_csv = "nope,foo\n1,2\n3,4\n".encode("utf-8")
    files = [("files", ("bad.csv", io.BytesIO(bad_csv), "text/csv"))]
    response = client.post("/upload", files = files)

    assert response.status_code == 422
    assert "date" in response.json()["detail"].lower()