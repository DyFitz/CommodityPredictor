"""
Paths — one place that decides where the backend reads and writes files.

    - Every location is resolved from this file's own position, never from the
      current working directory, so uploads and reads always agree however the
      backend is started.
    - Two environment variables can move the writable folders elsewhere. The
      tests use them to keep the real app/data and app/models folders untouched:
          COMMODITY_PREDICTOR_DATA_DIR    uploaded and combined CSVs
          COMMODITY_PREDICTOR_MODELS_DIR  trained model files (.joblib)
"""
from __future__ import annotations

import os
from pathlib import Path

# The /backend/app folder: this file lives in /backend/app/utils/
APP_DIR = Path(__file__).resolve().parents[1]

DATA_DIR_ENV = "COMMODITY_PREDICTOR_DATA_DIR"
MODELS_DIR_ENV = "COMMODITY_PREDICTOR_MODELS_DIR"


def data_dir() -> Path:
    """Folder for uploaded and combined CSVs (default: /backend/app/data)."""
    override = os.environ.get(DATA_DIR_ENV)
    return Path(override).resolve() if override else APP_DIR / "data"


def models_dir() -> Path:
    """Folder for trained model files (default: /backend/app/models)."""
    override = os.environ.get(MODELS_DIR_ENV)
    return Path(override).resolve() if override else APP_DIR / "models"
