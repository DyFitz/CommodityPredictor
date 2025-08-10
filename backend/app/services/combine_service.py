"""
Service for handling dataset uploads and combination.

This service encapsulates all logic for:
    - Saving uploaded CSV files into a persistent location under app/data/
    using unique, collision resistant filenames (timestamp + UUID);
    - Merging newly uploaded datasets into a single, combined dataset that
    downstream steps (training/prediction) can use;
    - Maintaining both:
       1) a versioned combined file (immutable);
       2) a convenience combined file named combined_data.csv (always latest).
    - Optionally deduplicating rows using a generated row level id
    of the form YYYYMMDD_<8hex>.

Keeping this logic in a service (rather than the route) makes the API layer
simple and testable, while centralising file/merge behaviour in one place.
This also supports modularity (easy to swap in new logic without touching the routes).
"""

# Helps avoid NameError when hinting classes/functions that are defined later.
from __future__ import annotations

from pathlib import Path    # filesystem paths
from datetime import datetime, timezone   # timestamps for filenames & manifest
import uuid # short random suffixes for uniqueness
import shutil   # efficient streamed file save
import json # write a manifest for traceability
import pandas as pd # CSV IO + merging/dedup + data handling
from fastapi import UploadFile  # file wrapper used by the upload route

# Column used for date parsing in row level IDs - change here if the schema differs.
DATE_COL = "date"


class CombineService:
    """
    Service for saving uploads and producing combined datasets.

    Behaviour:
        - Save each uploaded file to app/data/ with a timestamp + UUID name.
        - Merge new rows into a versioned combined CSV:
            combined_YYYYmmdd_HHMMSS_<8hex>.csv
        - Refresh/update a convenience copy:
            combined_data.csv
        - Ensure a per-row unique id column exists - generate if missing.
        - Optionally drop duplicates by id.
    """

    def __init__(self, app_dir: Path):
        """
        Args:
            - app_dir: Path to the app/ directory (e.g., passed from the route).
        """
        self.app_dir = app_dir
        self.data_dir = self.app_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Convenience pointer to the latest combined dataset
        self.latest_combined = self.data_dir / "combined_data.csv"

        # JSON manifest recording versioned combined outputs over time
        self.manifest_path = self.data_dir / "datasets_manifest.json"

    def _timestamped_name(self, original: str) -> str:
        """
        Create a unique filename based on original name + timestamp + short UUID.

        Example: data_20250810_142301_ab12cd34.csv
        """
        stem = Path(original).stem
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rand = uuid.uuid4().hex[:8]
        return f"{stem}_{ts}_{rand}.csv"

    def _new_combined_name(self) -> Path:
        """
        Generate the name for a new versioned combined CSV.

        Example: combined_data_20250810_142301_ab12cd34.csv
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rand = uuid.uuid4().hex[:8]
        return self.data_dir / f"combined_{ts}_{rand}.csv"

    def _row_uuid(self, row) -> str:
        """
        Build a row level unique ID like: YYYYMMDD_<8-hex>.

        - If the row has a valid DATE_COL, use that date;
        - Otherwise fall back to today's date in UTC.
        """
        try:
            # Try to parse the row's date (series/dictcstyle access both work)
            d = pd.to_datetime(row[DATE_COL], errors="coerce")
            if pd.isna(d):
                raise ValueError("bad date")
            date_str = d.strftime("%Y%m%d")
        except Exception:
            date_str = datetime.now(timezone.utc).strftime("%Y%m%d")

        return f"{date_str}_{uuid.uuid4().hex[:8]}"

    def _add_row_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure id exists for every row, inserting as the first column if absent.
        """
        if "id" not in df.columns:
            # Insert at column 0 to make IDs visible and consistent.
            df.insert(0, "id", df.apply(self._row_uuid, axis=1))
        return df

    def _update_manifest(self, new_file: Path, sources: list[str], rows: int) -> None:
        """
        Append an entry to datasets_manifest.json for traceability.

        Args:
            - new_file: the versioned combined dataset just written.
            - sources: filenames of uploads that were merged.
            - rows: total number of rows in the combined dataset.
        """
        entry = {
            "file": new_file.name,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "rows": rows,
            "sources": sources,
        }
        try:
            if self.manifest_path.exists():
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            else:
                manifest = {"history": []}
        except Exception:
            # If the manifest is unreadable/corrupt, start a fresh one safely.
            manifest = {"history": []}

        manifest["history"].append(entry)
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def save_upload(self, up: UploadFile) -> Path:
        """
        Persist an uploaded file to storage with a unique name.

        Args:
            - up: FastAPI UploadFile (streamed file object + metadata).

        Returns:
            - Path: full path to the saved file.
        """
        new_name = self._timestamped_name(up.filename)
        path = self.data_dir / new_name

        # Stream bytes from the upload into the destination path efficiently.
        with path.open("wb") as f:
            shutil.copyfileobj(up.file, f)

        return path

    def merge_into_combined(self, saved_paths: list[Path], dedup: bool = False) -> Path:
        """
        Merge saved CSVs into a combined dataset, version it, and update the latest copy.

        Steps:
            1) Read each saved CSV and ensure each row has a unique id;
            2) Concatenate new frames together;
            3) If a previous latest combined exists, append to it (grow the dataset);
            4) Optionally drop duplicates by id;
            5) Write:
                - A versioned combined;
                - A convenience combined at combined_data.csv (always latest).
            6) Record the operation in the JSON manifest.

        Args:
            - saved_paths: list of newly saved CSV paths to include;
            - dedup: if True, drop duplicates on the id column.

        Returns:
            - Path: the path to the versioned combined dataset.
        """
        frames = []
        for p in saved_paths:
            df = pd.read_csv(p)
            df = self._add_row_ids(df)  # Ensure every row can be traced back uniquely
            frames.append(df)

        # Combine just the inputs from this upload batch (could be empty)
        new_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

        # If a latest combined already exists, keep appending to build history
        if self.latest_combined.exists():
            existing = pd.read_csv(self.latest_combined)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df

        # Optional deduplication by the generated row ID
        if dedup and "id" in combined.columns:
            combined = combined.drop_duplicates(subset=["id"], keep="first")

        # 1) Write a versioned combined dataset (immutable)
        versioned_path = self._new_combined_name()
        combined.to_csv(versioned_path, index=False)

        # 2) Overwrite the convenience copy combined_data.csv so training defaults work
        combined.to_csv(self.latest_combined, index=False)

        # 3) Update the manifest with metadata about this combination event
        self._update_manifest(versioned_path, [p.name for p in saved_paths], rows=len(combined))

        return versioned_path