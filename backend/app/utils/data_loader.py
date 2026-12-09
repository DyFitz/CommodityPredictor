"""
DataLoader — minimal CSV fetching utilities for the app.

    - This module just finds and reads CSVs.
    - Schema checks (e.g., presence of a date column) belong to services/models.
"""
from __future__ import annotations

from pathlib import Path    # safe filesystem paths
import pandas as pd         # used only to read CSVs into DataFrames

from app.utils.paths import APP_DIR, data_dir


class DataLoader:
    """
    Load CSV datasets from the application.

    Parameters:

        app_dir : Path | None
            Root app directory. If None, inferred from this file's location.
        data_subdir : str
            Subdirectory under app_dir where CSVs are stored. Default: "data".
        combined_name : str
            Canonical combined CSV filename. Default: "combined_data.csv".

    Instances stateless apart from computed paths. Construct one whenever 
    a CSV needs read, or reuse the same instance.
    """
    def __init__(self, app_directory: Path | None = None, data_subdirectory: str = "data",
                 combined_name: str = "combined_data.csv") -> None:
        
        # If caller didn't provide app_dir, use the shared data folder from app.utils.paths,
        # which is the same folder the upload route writes to
        self.app_dir = app_directory or APP_DIR

        # Set the data directory (e.g., /backend/app/data) and make sure it exists
        self.data_dir = self.app_dir / data_subdirectory if app_directory else data_dir()
        self.data_dir.mkdir(parents = True, exist_ok = True)    # safe if already exists

        # Remember the latest combined filename and absolute path
        self.combined_name = combined_name
        self.combined_path = self.data_dir / self.combined_name

    def load_combined_data(self) -> pd.DataFrame | None:
        """
        Load the canonical combined CSV if it exists.

        Returns:

            pd.DataFrame | None
                - DataFrame of combined_data.csv if present
                - None if the file does not exist
        """
        # Check for the canonical file first - return it if found
        if self.combined_path.exists():
            return pd.read_csv(self.combined_path)
        return None # otherwise signal "not available" to the caller

    def latest_csv(self, path: Path | None = None) -> Path | None:
        """
        Find the most recently modified CSV in a target directory.

        Parameters:

            path : Path | None
                Directory to scan. Defaults to this instance's data_dir.

        Returns:

            Path | None
                - Path to the newest .csv file by modification time
                - None if no CSV files are present
        """
        # Use provided folder or default to the instance's data directory
        folder = Path(path) if path else self.data_dir

        # Collect all CSV files in the folder
        files = list(folder.glob("*.csv"))
        if not files:
            return None
        
        # Sort by last modified time (descending) and pick the newest
        files.sort(key = lambda file_path: file_path.stat().st_mtime, reverse = True)
        return files[0]

    def load_latest_data(self, path: Path | None = None) -> pd.DataFrame | None:
        """
        Load a CSV for downstream processing with this preference order:

            1) app/data/combined_data.csv (if present)
            2) otherwise, the most recently modified CSV in the folder

        Parameters:

            path : Path | None
                Optional directory to search for the latest CSV if the canonical
                combined file is not present. Defaults to this instance's data_dir.

        Returns:

            pd.DataFrame | None
                - DataFrame of the canonical combined file, if available
                - OR DataFrame of the newest CSV in the directory
                - OR None if no CSVs were found
        """
        # First try to load the canonical combined dataset
        combined = self.load_combined_data()
        if combined is not None:
            return combined

        # Otherwise, locate the newest CSV in the target directory
        csv_path = self.latest_csv(path)
        if not csv_path:
            # No CSVs at all then signal caller to handle "no data" case
            return None
        
        # Read and return the newest CSV
        return pd.read_csv(csv_path)