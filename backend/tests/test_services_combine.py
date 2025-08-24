"""
CombineCSV service unit tests (no FastAPI).

What is verified:
    - duplicate column disambiguation when two files share the same column name;
    - missing required date column -> ValueError;
    - outer join behaviour preserves the union of dates in ascending order.

These are unit tests against the service layer only (no HTTP).
"""
from __future__ import annotations
from pathlib import Path
import io
import pandas as pd
import pytest
from fastapi import UploadFile

from app.services.combine_csv import CombineCSV, DATE_COLUMN


def _csv_bytes(df: pd.DataFrame) -> bytes:
    """Return an in memory CSV (bytes) for a small DataFrame (used to simulate uploads)."""
    return df.to_csv(index = False).encode("utf-8")

def _upload(combine_service: CombineCSV, items):
    """Helper to call save_uploads() with in-memory UploadFile objects."""
    files = [UploadFile(filename = name, file = io.BytesIO(data)) for name, data in items]
    return combine_service.save_uploads(files)

def test_disambiguates_duplicate_columns(tmp_path: Path):
    """Two inputs share column 'x' -> one should be suffixed (e.g., 'x__2')."""
    combine_service = CombineCSV(base_directory = tmp_path)

    df1 = pd.DataFrame({DATE_COLUMN: ["2024-01-01"], "x": [1]})
    df2 = pd.DataFrame({DATE_COLUMN: ["2024-01-01"], "x": [2]})

    _upload(combine_service, [("a.csv", _csv_bytes(df1)), ("b.csv", _csv_bytes(df2))])
    combined_path = combine_service.combine()
    combined_df = pd.read_csv(combined_path)

    columns = [column for column in combined_df.columns if column != DATE_COLUMN]
    # Expect original plus suffixed disambiguation (e.g., "x", "x__2")
    assert "x" in columns and any(column.startswith("x__2") for column in columns)

def test_missing_date_column_raises(tmp_path: Path):
    """A CSV without DATE_COLUMN should raise ValueError during combine()."""
    combine_service = CombineCSV(base_directory = tmp_path)
    invalid_df = pd.DataFrame({"not_date": [1], "x": [2]})
    _upload(combine_service, [("bad.csv", _csv_bytes(invalid_df))])

    with pytest.raises(ValueError):
        combine_service.combine()

def test_outer_join_preserves_all_dates(tmp_path: Path):
    """Outer join behavior preserves union of dates in ascending order."""
    combine_service = CombineCSV(base_directory=tmp_path)

    left_df = pd.DataFrame({DATE_COLUMN: ["2024-01-01", "2024-01-03"], "a": [1, 3]})
    right_df = pd.DataFrame({DATE_COLUMN: ["2024-01-02"], "b": [2]})

    _upload(combine_service, [("a.csv", _csv_bytes(left_df)), ("b.csv", _csv_bytes(right_df))])
    combined_df = combine_service.combine()
    combined_df = pd.read_csv(combined_df)

    # Union of dates should be in ascending order
    assert list(combined_df[DATE_COLUMN]) == ["2024-01-01", "2024-01-02", "2024-01-03"]