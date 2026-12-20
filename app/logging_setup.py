"""Logging configuration: console output plus a rotating file in `logs/`."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config import get_settings

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_FILE_NAME = "app.log"
MAX_LOG_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3

NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "urllib3", "sentence_transformers", "faiss", "filelock")
QUIET_LOGGERS = ("huggingface_hub",)

_CONFIGURED_FLAG = "_eka_logging_configured"


def setup_logging(level: str | None = None, log_dir: Path | None = None) -> None:
    """Configure the root logger with console and rotating-file handlers."""
    root = logging.getLogger()
    if getattr(root, _CONFIGURED_FLAG, False):
        return

    os.environ.setdefault("HF_HUB_VERBOSITY", "error")

    settings = get_settings()
    level = level or settings.log_level
    log_dir = log_dir or settings.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_dir / LOG_FILE_NAME,
        maxBytes=MAX_LOG_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)

    setattr(root, _CONFIGURED_FLAG, True)
