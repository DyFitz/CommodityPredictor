"""
This module defines the ModelManager class, the central controller for
handling all ML models in the backend.

The ModelManager is responsible for:
    - Registration: keeping track of which models are available and
    their associated training and prediction functions;
    - Persistence: saving and loading trained models locally
    in a standardised way using Joblib;
    - Orchestration: acting as the bridge between FastAPI routes
    (upload -> train -> predict) and the actual ML model logic.

In a modular backend, it is not important for the API routes to know how
to train or predict for each specific model. Instead, the ModelManager routes
to the chosen model and function for the date and saves the files.

Design:
    - Makes adding new models easy;
    - Ensures consistency in how models are stored, loaded, and executed;
    - Reduces code duplication and risk of mistakes.
"""

from __future__ import annotations

from pathlib import Path    # filesystem paths
from typing import Callable, Dict, Any, Optional    # Type hints for clarity and linting.
import joblib   # For saving and loading Python objects (e.g., trained ML models).

class ModelManager:
    """
    ModelManager is an object oriented controller class for handling ML models
    in a modular and reusable way.

    - Decouples model code from route code;
    - Makes it easy to add or swap models without changing the entire backend;
    - Standardises the save/load process for all models.

    A bundle is a dictionary returned by each trainer, containing:
        - model: the trained ML model object;
        - meta: metadata like features, training date, and source CSV name;
        - model_type: a string to identify how to interpret the model.
    """
    def __init__(self, app_dir: Optional[Path] = None) -> None:
        self._trainers: Dict[str, Callable[..., Any]] = {}  # Map of model name -> training function.
        self._predictors: Dict[str, Callable[..., Any]] = {}    # Map of model name -> prediction function.

        # Determine application root directory
        self.app_dir = app_dir or Path(__file__).resolve().parents[1]

        # Define directories for models and datasets
        self.models_dir = self.app_dir / "models"
        self.data_dir = self.app_dir / "data"

        # Ensure directories exist
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def register_model(
        self,
        name: str,
        trainer: Callable[..., Any],
        predictor: Callable[..., Any],
    ) -> None:
        """
        Registers a new model in the manager.

        Parameters:
            - name (str): identifier for the model (e.g., 'qrf');
            - trainer (Callable): function that trains the model and returns a bundle;
            - predictor (Callable): function that generates predictions from a trained model.
        """
        self._trainers[name] = trainer
        self._predictors[name] = predictor

    def has_model(self, name: str) -> bool:
        """
        Checks if a model is registered for both training and prediction.

        Parameters:
            - name (str): model name.

        Returns:
            - bool: True if both trainer and predictor are registered.
        """
        return name in self._trainers and name in self._predictors

    def get_model_path(self, name: str) -> Path:
        """
        Gets the file path where the model bundle is stored.

        Parameters:
            - name (str): model name.

        Returns:
            - Path: full file path to the saved .joblib file.
        """
        return self.models_dir / f"{name}.joblib"

    def save_bundle(self, name: str, bundle: dict) -> Path:
        """
        Saves a model bundle locally using Joblib.

        Parameters:
            - name (str): model name;
            - bundle (dict): dictionary containing model and metadata.

        Returns:
            - Path: path where the model was saved.
        """
        path = self.get_model_path(name)
        joblib.dump(bundle, path)
        return path

    def load_bundle(self, name: str) -> dict:
        """
        Loads a saved model bundle locally.

        Parameters:
            - name (str): model name.

        Returns:
            - dict: the loaded bundle.

        Raises:
            - FileNotFoundError: if the model file doesn't exist.
        """
        path = self.get_model_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return joblib.load(path)

    def train(self, name: str, **kwargs) -> Path:
        """
        Trains a registered model and saves it.

        Parameters:
            - name (str): model name;
            - **kwargs: extra arguments to pass to the model's trainer.

        Returns:
            - Path: path to the saved model bundle.

        Raises:
            - ValueError: if the model name is not registered.
        """
        if name not in self._trainers:
            raise ValueError(f"No trainer registered for '{name}'")
        
        # The trainer function should return a bundle dict.
        bundle = self._trainers[name](**kwargs)

        # Save the bundle and return the path.
        return self.save_bundle(name, bundle)

    def predict(self, name: str, **kwargs) -> dict:
        """
        Runs prediction using a registered model.

        Parameters:
            - name (str): model name;
            - **kwargs: extra arguments to pass to the model's predictor.
            - The predictor always receives the loaded bundle as 'bundle'.

        Returns:
            - dict: prediction results.

        Raises:
            - ValueError: if the model name is not registered.
        """
        if name not in self._predictors:
            raise ValueError(f"No predictor registered for '{name}'")
        
        # Load the trained bundle locally
        bundle = self.load_bundle(name)

        # Pass the bundle to the predictor function
        return self._predictors[name](bundle=bundle, **kwargs)

# Singleton instance used across the app so that all routes and services
# share the same model registry and model directory.
manager = ModelManager()