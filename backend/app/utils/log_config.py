"""
Centralised logging configuration for the backend.

Purpose:

    Provide a small, reusable helper that configures both:
    - A file handler (persistent logs written locally);
    - A console handler (logs shown in the terminal).

Usage (called once at startup in app/app.py).
"""
from __future__ import annotations

import logging              # logger
from pathlib import Path    # # safe filesystem paths

class LoggerConfig:
    """
    Configure and return a named logger with file plus console handlers.

    Parameters:

        logs_dir : Path | None
            Base directory where the log file will be written. If None, this class
            derives a default /backend/logs folder relative to this file.
        filename : str
            Log file name inside logs_dir. Default is "server.log".

    Design:

        - Keep the logger name application specific (default "opus_equi") so other
        libraries' root loggers are unaffected.
        - Ensure the logs directory exists upfront to prevent handler failures.
    """
    def __init__(self, logs_dir: Path | None = None, filename: str = "server.log") -> None:
        """
        Initialise the logs directory and compute the absolute log file path.

        Parameters:

            logs_dir : Path | None
                Optional explicit logs directory. If omitted, compute a default
                /backend/logs path using Path(__file__).resolve().parents[2].
            filename : str
                File name for the log file (e.g., "server.log").
        """
        # Use the provided directory, or compute /backend/logs`
        base = logs_dir or (Path(__file__).resolve().parents[2] / "logs")
        base.mkdir(parents=True, exist_ok=True) # safe if it already exists

        # Store the full path to the final log file
        self.log_file_path = base / filename

    def setup_logger(self, name: str = "opus_equi") -> logging.Logger:
        """
        Create a configured logger with file plus console handlers.

        Parameters:

            name : str
                The logger name to configure. Use the same name everywhere
                (default: "opus_equi") and retrieve it with logging.getLogger(name).

        Returns:

            logging.Logger
                The configured logger instance.
        """
        logger = logging.getLogger(name)    # fetch the named logger

        # If this logger already has handlers, it's already configured so just return it
        if logger.handlers:
            return logger

        # Set the baseline level for this logger (handlers can further filter)
        logger.setLevel(logging.INFO)

        # Define a simple, readable format including timestamp, logger name, level, and message
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

        # Writes locally for auditing and debugging
        file_handler = logging.FileHandler(self.log_file_path, encoding="utf-8")    # persistent file
        file_handler.setLevel(logging.INFO)                                         # write info and above to the file
        file_handler.setFormatter(formatter)                                        # apply the shared formatter
        logger.addHandler(file_handler)                                             # attach to the named logger

        # Prints to the console (stderr by default)
        stream_handler = logging.StreamHandler()    # console output for local dev/container logs
        stream_handler.setLevel(logging.INFO)       # print info and above
        stream_handler.setFormatter(formatter)      # same readable format
        logger.addHandler(stream_handler)           # attach to the named logger

        # Return the fully configured logger
        return logger