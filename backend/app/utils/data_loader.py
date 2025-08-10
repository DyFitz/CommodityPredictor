"""
This module provides utility functions for locating and loading CSV data files
used by the backend ML system.

Responsibilities:
    - Determining the most recent CSV file in a target directory;
    - Loading that file into a pandas DataFrame for further processing.

Key points:
    - This module avoids mutating the data — no preprocessing, validation,
    or feature engineering is done here. That is handled by other components;
    - The functions are general enough to work on any CSV in the data directory.
"""

from pathlib import Path    # filesystem handling
import pandas as pd # for reading CSV files

# Determine the absolute path to the app directory (parent of current file's folder)
APP_DIR  = Path(__file__).resolve().parents[1]

# Define the location where all data CSV files will be stored: app/data
DATA_DIR = APP_DIR / "data"

# Ensure the data directory exists so other parts of the system can write/read files
DATA_DIR.mkdir(parents=True, exist_ok=True)

def latest_csv(path: Path | None = None) -> Path | None:
    """
    Find the most recently modified CSV file in the given directory.

    Parameters:
        - path : Path | None;
        - Optional custom directory to search in. If None, defaults to DATA_DIR.

    Returns:
        - Path | None;
        - The Path to the latest CSV file, or None if no CSV files exist.

    - Sorting is done by modification time (most recent first);
    - This function does not open the file, just returns the path;
    - Used by training and prediction routines to always operate
    on the most up-to-date dataset.
    """
    folder = Path(path) if path else DATA_DIR

    # Sort all CSV files by last modified time, descending
    files = sorted(folder.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None

def load_latest_data(path: Path | None = None) -> pd.DataFrame | None:
    """
    Load the most recent CSV into a pandas DataFrame without altering its content.

    Parameters:
        - path : Path | None;
        - Optional custom directory to search in. If None, defaults to DATA_DIR.

    Returns:
        - pd.DataFrame | None;
        - The loaded DataFrame if a CSV exists, or None if no CSV was found.

    - No additional columns are added or removed here;
    - No missing value handling or type conversion is done as downstream
    services are responsible for preprocessing;
    - This function is safe to call in contexts where raw data is required.
    """
    csv = latest_csv(path)
    if not csv:
        return None
    
    # Load CSV data into memory
    return pd.read_csv(csv)