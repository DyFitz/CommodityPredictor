"""
CombineCSV service — saving and combining CSV uploads for downstream modelling.

This module provides a small focused service class that:
    1) Saves uploaded CSV files into a persistent folder (e.g., app/data/),
    using unique names to avoid collisions.
    2) Combines only the mostcrecent upload batch into a single dataset by
    outer joining on a required date column, sorting, and deduplicating.
    3) Writes both:
        - an immutable snapshot: combined_data_<uuid>.csv
        - a convenience latest file: combined_data.csv  (overwritten with each combination)

Design notes:

    - Routes remain thin: the FastAPI route injects files and delegates to this service.
    - The service tracks the exact files saved in the last request. Combine() only
    touches those (does not scan the entire folder).
    - Column name collisions (non date columns) within a batch are disambiguated by
    suffixing with "__<file_index + 1>" so no columns are lost in the join.

Error mapping:

    - FileNotFoundError: when combine() is called without a prior save_uploads()
    - ValueError: when a CSV is readable but lacks the required date column
    - RuntimeError: when a CSV cannot be read due to an underlying IO/parsing error
"""
from __future__ import annotations

from pathlib import Path                # safe filesystem paths
from fastapi import UploadFile          # FastAPI's streamed file abstraction for multipart/form data
import pandas as pd                     # Pandas for dataframes
import uuid                             # short random IDs for unique filenames
import hashlib                          # SHA256 used to deduplicate files by content
import re                               # strip the saved-file suffix from names in messages
from functools import reduce            # chaining merges when combining many frames
import logging                          # logger

DATE_COLUMN = "date"   # constant for date column (join key)

logger = logging.getLogger("opus_equi") # uses the project’s central logger

class CombineCSV:
    """
    Save raw CSV uploads and build a cleaned combined dataset (outer join on date).

    Public API:

        - save_uploads(files: List[UploadFile], dedup: bool = True) -> List[Path]
            Persist files for the current request and remember their paths.
            Optionally skip exact duplicates (within this request) by hashing bytes.
    """
    def __init__(self, base_directory: Path, combined_name: str = "combined_data.csv"):
        """
        Parameters:

            base_dir : Path
                Directory where raw uploads and combined datasets are stored.
            combined_name : str
                File name for the latest combined dataset (overwritten each combination).
        """
        # Store target folder - create it so later writes never fail on missing directories
        self.base_dir = base_directory
        self.base_dir.mkdir(parents = True, exist_ok = True)

        # The stable, convenience filename users/data_loader will load by default
        self.combined_name = combined_name
        self.combined_path = self.base_dir / self.combined_name

        # Tracks the exact files written by the most recent save_uploads() call.
        self._last_saved_paths: list[Path] = []

        # Plain-English notes from the last combine() (e.g., repeated dates that were resolved)
        self.warnings: list[str] = []

    def save_uploads(self, files: list[UploadFile], dedup: bool = True) -> list[Path]:
        """
        Save raw uploaded CSVs into base_dir as <stem>_<uuid>.csv and remember the batch.

        Parameters:
        ----------
            files : List[UploadFile]
                Incoming files from the FastAPI route (form data).
            dedup : bool
                If True, skip saving exact duplicate files within this single request.
                Dedup is done by hashing raw bytes with SHA256.

        Returns:

            List[Path]
                Absolute paths of files written to disk.
        """
        saved_paths: list[Path] = []                        # accumulate successful writes
        seen_hashes: set[str] = set() if dedup else set()   # content hashes for dedup

        for f in files:
            # Read entire file content into memory
            raw = f.file.read()

            # Try to rewind the file pointer so callers/tests could reread if necessary
            try:
                f.file.seek(0)  # reset stream just in case the caller needs it again
            except Exception:
                # If streams don't support seek
                pass

            # Skip empty uploads (no bytes)
            if not raw:
                logger.info("Skipping empty upload file.")
                continue

            # Within request deduplication by content (exact byte identical files)
            if dedup:
                sha = hashlib.sha256(raw).hexdigest()
                if sha in seen_hashes:
                    logger.info("Skipping duplicate file within the same request.")
                    continue
                seen_hashes.add(sha)

            # Build a unique, collision resistant output filename: <original_stem>_<8-hex-uuid><.csv>
            stem = Path(f.filename or "upload.csv").stem or "upload"
            extension = (Path(f.filename or "upload.csv").suffix or ".csv").lower()
            uuid_suffix = uuid.uuid4().hex[:8]  # short suffix
            saved_name = f"{stem}_{uuid_suffix}{extension}"

            # Write bytes locally and record the final path for this batch.
            destination = self.base_dir / saved_name
            destination.write_bytes(raw)
            saved_paths.append(destination)
            logger.info(f"Saved upload to {destination}")

        # Remember exactly this batch so combine() knows which files to merge
        self._last_saved_paths = saved_paths[:]
        return saved_paths

    def combine(self) -> Path:
        """
        Combine ONLY the most recent upload batch into a single dataset.

        Process:

            1) Validate there's a recorded batch (save_uploads was called).
            2) Read each CSV with validation - ensure DATE_COLUMN exists and is datetime.
            3) Disambiguate non date columns to avoid collisions across files.
            4) Outer join all frames on DATE_COLUMN, sort, drop duplicate rows.
            5) Write:
                - snapshot: combined_data_<uuid>.csv (immutable)
                - latest: combined_data.csv (overwritten)
            6) Return the path to the latest combined file.

        Returns:

            Path
                Path to "<base_dir>/combined_data.csv" (latest/mutable file).
        """
        # Work with a copy so accidental mutations to the remembered batch don't leak
        csv_paths = self._last_saved_paths[:]
        if not csv_paths:
            # Nothing to combine because save_uploads() hasn't recorded a batch yet
            raise FileNotFoundError("No files recorded from the latest upload to combine.")

        # Each DataFrame will be appended here after validation and renaming
        dfs: list[pd.DataFrame] = []
        # Track non date column names already used as to suffix collisions
        existing_columns: set[str] = set()

        self.warnings = []

        # Load and sanitise each CSV in the batch
        for file_index, csv_path in enumerate(csv_paths):
            # 1) Read CSV - ensure DATE_COLUMN exists and is parsed as datetime
            df = self._load_csv_with_validation(csv_path)

            # 1b) One row per date. Repeated dates would multiply rows in the outer join,
            #     so keep the last row for each date (the latest entry in the file wins)
            repeated = int(df[DATE_COLUMN].duplicated().sum())
            if repeated:
                df = df.drop_duplicates(subset = [DATE_COLUMN], keep = "last")
                note = (f"{self._display_name(csv_path)}: {repeated} repeated date(s) found; "
                        "kept the last row for each date.")
                self.warnings.append(note)
                logger.warning(note)
            # 2) Ensure non date column names are unique across files in this batch
            df = self._disambiguate_non_date_columns(df, file_index, existing_columns)
            # 3) Store
            dfs.append(df)

        if not dfs:
            # In case all files were empty/invalid.
            raise ValueError("No valid CSV files could be read to combine.")

        # Merge every frame together on DATE_COLUMN using outer joins as to
        # preserve all dates present in any input.
        combined = reduce(lambda left, right: pd.merge(left, right, on = DATE_COLUMN, how = "outer"), dfs)

        # Sorting ensures chronological order. Dropping duplicate rows removes
        # accidental duplication caused by overlapping content.
        combined = combined.sort_values(DATE_COLUMN)
        combined = combined.drop_duplicates()

        # Write an immutable snapshot as to reference this exact run later
        snapshot_uuid = uuid.uuid4().hex[:8]
        snapshot_path = self.base_dir / f"combined_data_{snapshot_uuid}.csv"
        combined.to_csv(snapshot_path, index = False)
        logger.info(f"Wrote snapshot combined dataset: {snapshot_path}")

        # Overwrite the convenience latest file that downstream code expects.
        combined.to_csv(self.combined_path, index = False, mode = "w")
        logger.info(f"Updated latest combined dataset: {self.combined_path}")

        return self.combined_path

    @staticmethod
    def _display_name(path: Path) -> str:
        """The name the user uploaded, without the "_<8 hex>" suffix added when saving."""
        return re.sub(r"_[0-9a-f]{8}(?=\.[^.]*$|$)", "", path.name)

    def _load_csv_with_validation(self, path: Path) -> pd.DataFrame:
        """
        Read a CSV from disk and validate that it contains a DATE_COLUMN

            - Reads the file into a DataFrame.
            - Ensures DATE_COLUMN exists - raises ValueError otherwise.
            - Coerces DATE_COLUMN to datetime dtype for reliable downstream operations.
            - Reports the file, row and value of the first date that cannot be read.
        """
        try:
            df = pd.read_csv(path)  # may raise parse/IO errors
        except Exception as e:
            # Wrap lower level exceptions in a RuntimeError to signal read failure
            raise RuntimeError(f"Error reading {path.name}: {e}")

        # Enforce required schema - DATE_COLUMN must exist in the CSV header row
        if DATE_COLUMN not in df.columns:
            raise ValueError(f"File {path.name} missing required '{DATE_COLUMN}' column.")

        # Normalise the date type early - downstream merges/sorts rely on datetime.
        # Unreadable dates become NaT so the first one can be reported precisely.
        raw_dates = df[DATE_COLUMN]
        parsed = pd.to_datetime(raw_dates, errors = "coerce")
        bad = parsed.isna() & raw_dates.notna() & (raw_dates.astype(str).str.strip() != "")
        if bad.any():
            first = int(bad.idxmax())
            raise ValueError(f"File {self._display_name(path)}, row {first + 2} (counting the header as row 1), "
                             f"column '{DATE_COLUMN}': cannot read '{raw_dates.iloc[first]}' as a date. "
                             f"{int(bad.sum())} row(s) affected. Use a format such as 2025-06-30.")

        # Rows with an empty date cannot be placed on the timeline, so they are dropped
        df[DATE_COLUMN] = parsed
        return df.dropna(subset = [DATE_COLUMN])

    def _disambiguate_non_date_columns(self, df: pd.DataFrame, file_index: int, existing: set[str]) -> pd.DataFrame:
        """
        Ensure no non date column name collisions within the current batch.

            - For each non-date column, if the name already exists in "existing",
            repeatedly append a suffix "__{file_index + 1}" until a unique name is found.
            - Record all final names in "existing" to protect later files in the batch.

        Parameters:

            df : pd.DataFrame
                DataFrame just read from the CSV file.
            file_index : int
                Index of the file within the current batch.
                Used for the deterministic suffix "__{file_index + 1}".
            existing : Set[str]
                Set of column names already claimed by earlier files in this batch.

        Returns:

            pd.DataFrame
                A new DataFrame with non date columns uniquely named.
        """
        rename_map: dict[str, str] = {}

        # Iterate every column and decide if it needs a suffix
        for column in df.columns:
            if column == DATE_COLUMN:
                # Never rename the DATE_COLUMN as it's the join key
                continue

            new_column = column

            # If a name collision exists, keep appending the file specific suffix
            # until the name is unique (handles repeated collisions).
            while new_column in existing:
                new_column = f"{new_column}__{file_index + 1}"

            # Tracks any rename    
            if new_column != column:
                rename_map[column] = new_column

            # Reserve the name so later files cannot reuse it 
            existing.add(new_column)

        # Apply all renames at once for clarity and log what changed
        if rename_map:
            df = df.rename(columns = rename_map)
            logger.info(f"Disambiguated columns for file #{file_index + 1}: {rename_map}")

        return df