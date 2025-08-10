"""
app.utils package initialiser.
"""
from .data_loader import load_latest_data   # Locate and load the latest CSV dataset
from .log_config import setup_logger    # Create a configured application logger

# Explicit public API of this package
__all__ = [
    "load_latest_data",
    "setup_logger"
]