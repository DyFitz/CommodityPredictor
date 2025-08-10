"""
app.routes package initialiser.

Routers:
    - upload_router: handles file uploads (CSV datasets);
    - predict_router: handles model prediction requests.
"""

from .upload import router as upload_router
from .predict import router as predict_router

# __all__ specifies what gets imported when using "from app.routes import *"
__all__ = ["upload_router", "predict_router"]