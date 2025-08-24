"""
FastAPI route for uploading one or more CSV files, storing them with unique
names, and combining them into a single dataset.

POST /upload
    - multipart/form data with one or more files under the key "files"
    - optional query ?dedup=true|false (skip exact duplicates within the same request)

Response (on success):

    {
        "saved_files": ["<saved1.csv>", "<saved2.csv>", ...],
        "combined": "app/data/combined_data.csv"
    }

Error mapping (kept consistent with other routes):

    - 400: unsupported model
    - 404: dataset not found (no latest dataset or explicit data_path missing)
    - 422: invalid input/content (not CSV format, unreadable/empty CSV, validation errors)
    - 500: unexpected I/O or prediction failure
"""
from __future__ import annotations

# APIRouter: define endpoints for this module
# UploadFile: FastAPI's streamed file abstraction for multipart/form data
# File: declares the request body as file input(s)
# HTTPException: map Python errors to HTTP status codes/messages
# Query: declare/validate optional query params (e.g., data_path)
from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from pathlib import Path        # safe filesystem paths
from typing import List         # precise type for the files collection
import logging                  # logger

# Handles saving uploaded CSVs with unique names, deduplication on request, outer join on date
from app.services.combine_csv import CombineCSV

router = APIRouter()                    # FastAPI router for this module - the apo includes it under /upload
logger = logging.getLogger("opus_equi") # uses the project’s central logger

# Single service instance to handle the target data directly
service = CombineCSV(base_directory = Path("app/data"), combined_name = "combined_data.csv")

@router.post("")
async def upload(files: List[UploadFile] = File(None, description = "Upload one or more CSVs."),
                 dedup: bool = Query(True, description = "Skip saving duplicates within this request.")):
    """
    Upload CSV files and combine the most recent batch into a consolidated dataset.

    Parameters:

        files : list[UploadFile]
            Files sent as multipart/form data. If omitted/empty, returns HTTP 400.
        dedup : bool
            If True (default), files with identical content within this request
            are skipped (content hash deduplication inside the service).

    Returns:

        dict
            {
            "saved_files": ["<saved1.csv>", "<saved2.csv>", ...],
            "combined": "app/data/combined_data.csv"
            }
    """
    # Requires a minimum of one file
    if not files:
        raise HTTPException(status_code = 400, detail = "No files received.")

    try:
        # Save uploads into app/data with unique names.
        # If dedup = True, byte identical files within this request are skipped.
        saved_paths = service.save_uploads(files, dedup = dedup)

        
        # Combine the files on this request - outer join on date
        combined_path = service.combine()

        # Return a small, JSON serialisable summary
        return {"saved_files": [path.name for path in saved_paths], # just filenames for brevity
                "combined": str(combined_path)}                     # absolute/relative path string
    
    except ValueError as ve:
        # Semantic validation issues (e.g., a CSV missing the required date column)
        logger.exception("Validation error during upload/combine.")
        raise HTTPException(status_code = 422, detail = str(ve))
    
    except FileNotFoundError as fnf:
        # If combine() is called before save_uploads recorded a batch
        logger.exception("No files recorded for combination.")
        raise HTTPException(status_code = 404, detail = str(fnf))
    
    except RuntimeError as re:
        # Low level read errors surfaced by CombineCSV (e.g., pandas read failures)
        logger.exception("Runtime error during CSV reading.")
        raise HTTPException(status_code = 500, detail = str(re))
    
    except Exception as e:
        # Any other unexpected error path — log it with stack
        logger.exception("Unexpected error during upload/combine.")
        raise HTTPException(status_code = 500, detail = "Internal server error")