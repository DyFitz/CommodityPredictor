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

This structure ensures clean separation of concerns and future scalability.
"""
# Import FastAPI framework for creating API routes and app configuration
from fastapi import FastAPI

# Import route definitions from the routes folder (each is a dedicated API module)
from app.routes import upload_router, predict_router, train_router

# Import centralised logging setup function (to be expanded later)
from app.utils.log_config import LoggerConfig

# Initialise application logger
logger = LoggerConfig().setup_logger("opus_equi")
logger.info("Starting Opus Equi backend...")

# Create FastAPI application instance with metadata for documentation
app = FastAPI(title="Opus Equi", description="ML driven commodity price forecasting backend", version="1.0")

# Attach routers to specific paths and assign tags (for API documentation)
app.include_router(upload_router,  prefix="/upload",  tags=["Upload"])
app.include_router(train_router,   prefix="/train",   tags=["Train"])
app.include_router(predict_router, prefix="/predict", tags=["Predict"])

logger.info("Routers registered successfully.")