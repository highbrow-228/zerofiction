# Standard library imports
import logging
import sys
from pathlib import Path
from types import TracebackType
from typing import Optional


# Relative to the repo root
LOGS_DIR = Path("logs")

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(service: str) -> None:
    """Sends every log of the process to logs/<service>.log.

    The file gets DEBUG and up, the console only INFO and up
    so a long run shows its progress without the details.
    Libraries such as Docling log INFO and up to both.
    The service's own loggers are named "<service>.<module>".
    An error nothing catches is logged too, with its traceback.
    """
    LOGS_DIR.mkdir(exist_ok=True)

    file = logging.FileHandler(LOGS_DIR / f"{service}.log", encoding="utf-8")
    file.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)

    logging.basicConfig(
        level=logging.INFO,
        format=FORMAT,
        handlers=[file, console],
    )
    # Libraries stay at INFO, their DEBUG would flood the file
    logging.getLogger(service).setLevel(logging.DEBUG)

    sys.excepthook = log_uncaught


def log_uncaught(
    kind: type[BaseException],
    error: BaseException,
    traceback: Optional[TracebackType],
) -> None:
    """Logs an error that ends the process, instead of only printing it."""
    # Ctrl+C is not an error
    if issubclass(kind, KeyboardInterrupt):
        sys.__excepthook__(kind, error, traceback)
        return

    logging.getLogger().critical(
        "Uncaught error, the process stops",
        exc_info=(kind, error, traceback),
    )
