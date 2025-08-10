"""
This file initialises the services package and controls what symbols are 
exposed when the package is imported. 

Structure:
    - Imports the core service classes responsible for model management and 
    CSV dataset combination logic.
    - Defines __all__ to explicitly state what is considered the public API of 
    this package.
"""

# ModelManager is the main interface for registering, training, and predicting 
# with different ML models.
# manager is a singleton instance of ModelManager that is used throughout 
# the app so there is a single point of control for models.
from .model_manager import ModelManager, manager

# CombineService is a service class for combining multiple CSV files a single 
# dataset while ensuring consistent formatting and unique file names.
from .combine_service import CombineService

__all__ = [
    "ModelManager",
    "manager",
    "CombineService",
]