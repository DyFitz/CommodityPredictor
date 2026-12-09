"""
Model Manager.

Coordinates configuration driven training and prediction for the supported
time-series models (QRF and XGB). This module loads hyperparameters from
/app/config/models.json, constructs the appropriate model class, saves/loads
artifacts under /app/models/, and exposes a small API used by the routes:

    - manager.train(model_name: str, df: pd.DataFrame) -> dict
    - manager.predict(model_name: str, df: pd.DataFrame, target_date: str) -> dict

Error mapping:

    - FileNotFoundError: 404 Not Found (missing trained artifact)
    - ValueError: 422 Unprocessable Entity (schema/config problems)
    - RuntimeError: 500 Internal Server Error (logged by route)

Notes:

    - Models do not read JSON themselves, this manager loads the JSON and passes
    the config dict into the model constructor.
    - Required config keys for each model are enforced by _validate_config().
"""
from pathlib import Path    # safe filesystem paths
import json                 # for config
import os                   # for testing
import pandas as pd         # DataFrames

from ..models.qrf_model import QRFModel
from ..models.xgb_model import XGBoostForecastModel
from ..utils.paths import models_dir

# Required config keys per model
REQUIRED_CONFIG_KEYS = {"qrf": ["n_estimators", "quantiles", "lags", "rolling_window"],
                        "xgb": ["n_estimators", "max_depth", "learning_rate", "subsample",
                                "colsample_bytree", "quantiles", "lags", "rolling_window", "seed"]}


class ModelManager:
    """
    Central controller for managing forecasting models in a modular, object oriented way.
    """
    # Registry maps normalised model keys to concrete classes
    MODEL_REGISTRY = {"qrf": QRFModel, "xgb": XGBoostForecastModel}

    def __init__(self, app_dir: Path | None = None) -> None:
        """
        Initialise paths for config and model artifacts.

        Parameters:

            app_dir : Path | None
                Root application directory. If None, it defaults to the parent of
                the /services/ folder.
        """
        # Resolve the app root (defaults to "/backend/app")
        self.app_dir = app_dir or Path(__file__).resolve().parents[1]

        # Where trained artifacts live, e.g., "/backend/app/models"
        # (the default can be moved with COMMODITY_PREDICTOR_MODELS_DIR - see app.utils.paths)
        self.models_dir = self.app_dir / "models" if app_dir else models_dir()

        # Where hyperparameters live, e.g., "/backend/app/config/models.json"
        self.config_path = self.app_dir / "config" / "models.json"

        # Make sure the artifacts directory exists so saves won't fail later
        self.models_dir.mkdir(parents = True, exist_ok = True)

    def _validate_config(self, model_name: str, config: dict) -> None:
        """
        Check that the JSON block for model_name contains the required keys.
        """
        # Look up the small, curated list of required keys for this model
        required = REQUIRED_CONFIG_KEYS.get(model_name, [])

        # Flag anything missing or explicitly None
        missing_or_none = [key for key in required if key not in config or config[key] is None]
        if missing_or_none:
            raise ValueError(f"Invalid config for '{model_name}': missing/None keys: {sorted(missing_or_none)}")

    def load_config(self, model_name: str) -> dict:
        """
        Load models.json and return the config block for model_name.
        """
        # Read once per call
        with open(self.config_path, "r") as file:
            configs = json.load(file)

        # Ensure there's a block for this model
        if model_name not in configs:
            raise ValueError(f"Model {model_name} not found in {self.config_path}")

        config = configs[model_name]

        # Enforce a few required keys to catch broken configs early
        self._validate_config(model_name, config)
        return config

    def get_model_path(self, model_name: str) -> Path:
        """
        Compute the artifact path for the given model.

        Returns:

            Path
                e.g., "/backend/app/models/qrf.joblib"
        """
        return self.models_dir / f"{model_name.lower()}.joblib"

    def train(self, model_name: str, df: pd.DataFrame) -> dict:
        """
        Train a forecasting model and save it.

        Parameters:

            model_name : str
                Model identifier ("qrf", "xgb"). Routes lower case this before calling.
            df : pd.DataFrame
                Training dataset. Model classes validate schema (e.g., ensure "date").

        Returns:
            dict
                Minimal JSON-ready summary, e.g.:
                {
                    "status": "success",
                    "model": "qrf",
                    "saved_to": "/backend/app/models/qrf.joblib"
                }
        """
        # Ensure this model is supported
        if model_name not in self.MODEL_REGISTRY:
            raise ValueError(f"Unsupported model: {model_name}")

        # Load hyperparameters for this model from JSON (with the required key check)
        config = self.load_config(model_name)

        ################### FOR TESTING #############################
        # If TEST_MODE = 1, clamp certain params so unit tests finish quickly.
        if os.getenv("TEST_MODE") == "1":
            test_config = dict(config)  # shallow copy - don't mutate original
            # Clamp number of trees if present
            if "n_estimators" in test_config:
                try:
                    test_config["n_estimators"] = min(20, int(test_config["n_estimators"]))
                except Exception:
                    test_config["n_estimators"] = 20

            # Clamp tree depth only if not None
            if "max_depth" in test_config and test_config["max_depth"] is not None:
                try:
                    test_config["max_depth"] = min(3, int(test_config["max_depth"]))
                except Exception:
                    test_config["max_depth"] = 3
            config = test_config
        ####################### END OF TEST MODE ########################

        # Build the concrete model class (QRF/XGB) using the config dict
        model_class = self.MODEL_REGISTRY[model_name]
        model = model_class(config)

        # Delegate to the model to perform feature prep plus fitting
        model.fit(df, trained_on = "combined_csv")

        # Persist the trained artifact so /predict can load it later
        save_path = self.get_model_path(model_name)
        model.save(save_path)

        # Keep the return payload small and JSON serialisable
        return {"status": "success",
                "model": model_name,
                "saved_to": str(save_path),
                }

    def predict(self, model_name: str, df: pd.DataFrame, target_date: str) -> dict:
        """
        Generate a forecast using a trained model.

        Parameters:

            model_name : str
                Model identifier ("qrf", "xgb").
            df : pd.DataFrame
                Dataframe containing the historical series and features.
            target_date : str
                Forecast target date in YYYY-MM-DD.

        Returns:

            dict
                Forecast with quantiles, the exact keys come from the model class.
        """
        if model_name not in self.MODEL_REGISTRY:
            raise ValueError(f"Unsupported model: {model_name}")

        # Build a fresh model instance with its config (no heavy work yet)
        config = self.load_config(model_name)
        model_class = self.MODEL_REGISTRY[model_name]
        model = model_class(config)

        # Load the trained artifact (raises FileNotFoundError if missing)
        path = self.get_model_path(model_name)
        if not path.exists():
            raise FileNotFoundError(f"No trained {model_name} model found at {path}")
        model.load(path)

        # Delegate to the model for in-sample/forward logic and quantiles
        return model.predict(df, target_date)

# Expose one ModelManager instance for the running process so routes can reuse 
# the same configuration and artifact paths without reinitialising state on every request.
manager = ModelManager()    # singleton