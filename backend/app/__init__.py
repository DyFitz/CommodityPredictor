"""
Project Root init file.

This file makes the project root a Python package and provides a safe way
to expose the main FastAPI app object for external use (e.g., running the
server or importing in tests).
"""

# Attempt to import the FastAPI app instance from app/app.py.
# This is the central application object for the backend.
try:
    from app.app import app # Main FastAPI application instance
    __all__ = ["app"]   # Explicitly declare what should be exported

except ImportError:
    # Safe fallback to avoid circular import errors.
    # Instead just set an empty export list so package imports still work.
    __all__ = []