"""
Model config validation tests.

This module checks that ModelManager.load_config() fails fast when the
project's config/models.json is invalid (e.g., a required key is missing).
A temporary app directory (tmp_path) is created with a minimal models.json
omitting 'n_estimators' for xgb and assert that a ValueError is raised.
"""
from __future__ import annotations
import json
from pathlib import Path
import pytest
from app.services.model_manager import ModelManager

def test_config_missing_key_raises(tmp_path: Path):
    # Write a minimal models.json missing a required key for xgb (e.g., 'n_estimators')
    invalid_config = {"xgb": {
                      "lags": [1],
                      "rolling_window": 3,
                      # "n_estimators": 300,  (required and intentionally omitted)
                      "max_depth": 6,
                      "learning_rate": 0.1,
                      "subsample": 0.8,
                      "colsample_bytree": 0.8,
                      "seed": 42,
                      "quantiles": [0.05, 0.5, 0.95]
        }
    }

    # Creates a temporary app directory structure that the manager expects
    config_dir = tmp_path / "config"
    models_dir = tmp_path / "models"
    config_dir.mkdir(parents = True, exist_ok = True)
    models_dir.mkdir(parents = True, exist_ok = True)
    (config_dir / "models.json").write_text(json.dumps(invalid_config))

    # Points the manager at the temporary app directory
    manager = ModelManager(app_dir = tmp_path)

    with pytest.raises(ValueError):
        # load_config should choke before it gets to training
        manager.load_config("xgb")