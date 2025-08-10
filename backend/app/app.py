"""
This is the main entry point for the Opus Equi backend application.  
It configures and launches the FastAPI service for handling commodity price
forecasting based on ML models.

Key Features:
    - Uses a modular architecture where models, routes, and services are separate;
    - Employs an OOP based ModelManager to register, train, and predict with models;
    - Includes dedicated routes for:
        - Uploading CSV datasets;
        - Training ML models;
        - Predicting future commodity prices.
    - Designed for extensibility - more models can be added without modifying core logic;
    - Integrates centralised logging for debugging and monitoring.

Startup Flow:
    1) Logging setup -> create a named logger for the application;
    2) Model registration -> qrf model is added to the ModelManager (more to be added later);
    3) FastAPI app initialisation -> configure metadata and mount API routes;
    4) Routers registered -> Routes for upload, train, and predict are added to the app.

This structure ensures clean separation of concerns and future scalability.
"""
# Import FastAPI framework for creating API routes and app configuration
from fastapi import FastAPI

# Import route definitions from the routes folder (each is a dedicated API module)
from app.routes.upload import router as upload_router
from app.routes.train import router as train_router
from app.routes.predict import router as predict_router

# Import centralised logging setup function (to be expanded later)
from app.utils.log_config import setup_logger

# Import the ModelManager (OOP model handler) and a model implementation (QRF in this limited version)
from app.services.model_manager import manager
from app.models import qrf_model

# Initialise application logger
logger = setup_logger("opus_equi")
logger.info("Starting Opus Equi backend...")

# register models at startup (easy to add more later)
# This allows the system to dynamically call the correct model without hardcoding logic
manager.register_model("qrf", qrf_model.train, qrf_model.predict)

# Create FastAPI application instance with metadata for documentation
app = FastAPI(
    title="Opus Equi",
    description="ML driven commodity price forecasting backend",
    version="1.0",
)

# Attach routers to specific paths and assign tags (for API documentation)
# Tags help organise endpoints in FastAPI's auto-generated docs (/docs or /redoc)
app.include_router(upload_router,  prefix="/upload",  tags=["Upload"])
app.include_router(train_router,   prefix="/train",   tags=["Train"])
app.include_router(predict_router, prefix="/predict", tags=["Predict"])

logger.info("Routers registered successfully.")