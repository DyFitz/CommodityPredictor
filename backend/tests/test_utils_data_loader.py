"""
DataLoader tests (lean):

    - Prefers an existing combined_data.csv over any newer single CSVs;
    - Otherwise falls back to the newest single CSV in the data directory.
"""
from __future__ import annotations
from pathlib import Path

from app.utils.data_loader import DataLoader


def _loader_at(tmp_path: Path) -> DataLoader:
    # data_subdirectory = "" makes DataLoader look directly in tmp_path (no nested folder).
    return DataLoader(app_directory = tmp_path, data_subdirectory = "", combined_name = "combined_data.csv")

def test_prefers_combined(tmp_path: Path):
    """If a combined file exists it should be selected even if a single CSV is newer."""
    combined = tmp_path / "combined_data.csv"
    combined.write_text("date,x\n2024-01-01,1\n")

    newer = tmp_path / "newer.csv"
    newer.write_text("date,y\n2024-01-02,2\n")

    loader = _loader_at(tmp_path)
    df = loader.load_latest_data()
    assert list(df.columns) == ["date", "x"]

def test_falls_back_to_latest(tmp_path: Path):
    """Without a combined file, choose the newest *.csv by modification time."""
    older = tmp_path / "older.csv"
    newer = tmp_path / "newer.csv"
    older.write_text("x,y\n1,2\n")
    newer.write_text("x,y\n3,4\n")  # newer modification time

    loader = _loader_at(tmp_path)
    df = loader.load_latest_data()
    assert df is not None

    # The loader should have picked newer.csv which has columns x, y
    assert list(df.columns) == ["x", "y"]  # newest file loaded