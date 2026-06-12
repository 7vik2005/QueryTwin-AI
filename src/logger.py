"""
logger.py

Centralized structured logging for QueryTwin AI.

Provides colour-coded console output and a rotating
file log stored under ``logs/querytwin.log``.

Usage
-----
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Model loaded successfully")
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ============================================================
# LOG DIRECTORY
# ============================================================

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "querytwin.log"

# ============================================================
# FORMATS
# ============================================================

_FILE_FMT = (
    "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s"
)
_CONSOLE_FMT = (
    "%(asctime)s | %(levelname)-8s | %(message)s"
)
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


# ============================================================
# LOGGER FACTORY
# ============================================================

def get_logger(name: str) -> logging.Logger:
    """
    Return a project-wide logger with file + console handlers.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
    """

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ---- rotating file handler (10 MB, keep 3 backups) ----
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(_FILE_FMT, datefmt=_DATE_FMT)
    )

    # ---- console handler ----
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter(_CONSOLE_FMT, datefmt=_DATE_FMT)
    )

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # prevent duplicate logs when imported by Streamlit's reloader
    logger.propagate = False

    return logger
