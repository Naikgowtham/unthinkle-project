from __future__ import annotations

import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"
BACKEND_LOG_DIR = BASE_DIR / "backend" / "logs"
BACKEND_LOG_FILE = BACKEND_LOG_DIR / "backend.log"


LOG_DIR.mkdir(parents=True, exist_ok=True)
BACKEND_LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_app_logger() -> logging.Logger:
    """Return configured application logger.

    Writes to both logs/app.log and backend/logs/backend.log.
    """
    logger = logging.getLogger("unthinkle.app")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)

    backend_file_handler = logging.FileHandler(BACKEND_LOG_FILE)
    backend_file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(backend_file_handler)
    return logger


def log_query(query: str, results_count: int, search_time: float) -> None:
    """Log query text, result count, and latency in seconds."""
    logger = get_app_logger()
    logger.info(
        "Query executed | query=%s | results=%d | search_time=%.3fs",
        query,
        results_count,
        search_time,
    )
