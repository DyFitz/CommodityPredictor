"""
FastAPI route for uploading one or more CSV files, storing them with unique
names, and combining them into a single dataset.

This route is responsible for:
    - Accepting file uploads from the frontend (multipart/form data);
    - Storing each file in a persistent directory with a timestamp + UUID 
    to avoid filename collisions;
    - Merging all uploaded datasets into a single combined CSV for later 
    training/prediction;
    - Optionally deduplicating rows based on a generated unique id.

Data format assumptions:
    - The uploaded files are expected to be valid CSVs with the correct 
    schema for the ML model pipeline;
    - Row level unique IDs are added in the form: YYYYMMDD_<8hex>.

Security and safety:
    - This route avoids overwriting files by always saving with a unique 
    filename;
    - It uses exception handling to return clean JSON errors if processing fails.
"""

# FastAPI route utilities:
# APIRouter: allows this upload endpoint to be modular and separated from other routes;
# UploadFile and File: FastAPI's built-in way to handle file uploads in requests;
# HTTPException: used for returning proper HTTP error responses instead of crashing;
# Query: allows defining query parameters for the endpoint (such as dedup).
from fastapi import APIRouter, UploadFile, File, HTTPException, Query

# Path: file and directory path manipulation.
from pathlib import Path

# CombineService: custom service that handles saving files and merging them.
# This keeps the route logic clean and modular.
from app.services.combine_service import CombineService

# Creating an APIRouter so this endpoint can be included in the main FastAPI app.
router = APIRouter()

# APP_DIR points to the backend's "app" folder so CombineService knows where to store files.
APP_DIR = Path(__file__).resolve().parents[2] / "app"

# Create an instance of CombineService for handling file saving and merging.
service = CombineService(app_dir=APP_DIR)

@router.post("/")
async def upload_files(
    files: list[UploadFile] = File(...),
    dedup: bool = Query(False, description="Drop duplicates by generated 'id'")
):
    """
    Handle file uploads and merge them into one dataset.

    Steps:
        1) Save each uploaded file with a unique timestamp + UUID filename;
        2) Merge the uploaded files into a single combined CSV;
        3) Optionally deduplicate rows based on their generated id field;
        4) Return a JSON response with:
            - List of saved file names;
            - Name of the combined dataset file.

    Args:
        - files (list[UploadFile]):
        The list of CSV files to upload, coming from the front-end form.
        - dedup (bool):
        If True, remove duplicate rows based on generated IDs.

    Returns:
        dict:
            JSON with:
                message: status string;
                saved_files: filenames of saved uploads;
                combined: filename of merged dataset.

    Raises:
        HTTPException (500):
        If saving or merging files fails for any reason.
    """
    try:
        # Save each file and collect the saved file paths
        saved = [service.save_upload(f) for f in files]
        
        # Merge the saved files into a single combined CSV
        combined_path = service.merge_into_combined(saved, dedup=dedup)

        # Return success message with details
        return {
            "message": "Files uploaded and combined successfully",
            "saved_files": [p.name for p in saved],
            "combined": combined_path.name,
        }
    except Exception as e:
        # Catch any error and return an HTTP 500 with the error message
        raise HTTPException(status_code=500, detail=f"Failed to process files: {e}")