"""Logging helpers: a stream handler for the console and a file handler for artifacts."""

from __future__ import annotations

import logging
from pathlib import Path

LOG_FORMAT: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def configure_logging(artifacts_dir: Path, verbosity: int = logging.INFO) -> Path:
    """Install a console + file logger and return the log file path.

    The root logger is reset so that repeated ``python -m`` invocations in the
    same process (e.g. tests) do not accumulate duplicate handlers.
    """

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    log_file_path: Path = artifacts_dir / "run.log"

    root_logger: logging.Logger = logging.getLogger()
    root_logger.setLevel(verbosity)
    for existing_handler in list(root_logger.handlers):
        root_logger.removeHandler(existing_handler)

    formatter: logging.Formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler: logging.StreamHandler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(verbosity)
    root_logger.addHandler(console_handler)

    file_handler: logging.FileHandler = logging.FileHandler(
        log_file_path, mode="w", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(verbosity)
    root_logger.addHandler(file_handler)

    return log_file_path


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
