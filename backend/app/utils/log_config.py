"""
This module sets up and configures logging for the backend application.

* This function has not been fully implemented yet throughout the code.

Purpose:
    Centralised logging ensures that all parts of the backend application write logs 
    to a consistent location with the same format and log level. This file configures 
    both file logging (persistent logs written locally) and console logging 
    (real-time output to the terminal).

Structure:
    - LOGS_DIR: the directory where log files are stored (at the repository root);
    - LOG_FILE_PATH: the specific file where logs are recorded;
    - setup_logger(): the function to create and configure a logger instance.
"""

import logging
from pathlib import Path

# Define the directory for logs at the project root level.
# This ensures logs are stored outside of backend/ and frontend/
# so they are accessible regardless of service boundaries.
LOGS_DIR = (Path(__file__).resolve().parents[2] / "logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Full path to the log file where all log entries are stored.
LOG_FILE_PATH = LOGS_DIR / "server.log"

def setup_logger(name: str = "opus_equi") -> logging.Logger:
    """
    Create and configure a logger instance for the application.

    Parameters:
        - name : str

    Returns:
        - logging.Logger, a fully configured logger that writes to both a file and the console.

    Behaviour:
        - If a logger with the given name already exists and has handlers, 
        it is returned as is (to prevent duplicate log messages);
        - Sets the log level to INFO (logs INFO, WARNING, ERROR, CRITICAL);
        - Configures a consistent log message format: timestamp - logger_name - log_level - message;
        - Adds:
            1) FileHandler -> persists logs to LOG_FILE_PATH;
            2) StreamHandler -> outputs logs to the console.
    """
    logger = logging.getLogger(name)

    # Avoid adding handlers twice if logger already configured
    if logger.handlers:
        return logger

    # Set minimum severity level to INFO (ignore DEBUG unless changed)
    logger.setLevel(logging.INFO)

    # Define a standard log message format
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # File Handler (persistent logs)
    fh = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
    fh.setLevel(logging.INFO)   # Only log INFO and above
    fh.setFormatter(fmt)    # Apply formatting
    logger.addHandler(fh)   # Attach file handler to logger

    # Stream Handler (console logs)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger