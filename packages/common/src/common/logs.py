# Standard library imports
import logging
import sys
from contextvars import ContextVar
from pathlib import Path
from types import TracebackType
from typing import Optional


# Relative to the repo root
LOGS_DIR = Path("logs")

FORMAT = "%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"

# Set by the API of a service for each HTTP request
# a thread started for the request sees the same value
request_id: ContextVar[str] = ContextVar("request_id", default="-")


def setup_logging(service: str) -> None:
    """Sends every log of the process to logs/<service>.log.

    The file gets DEBUG and up, the console only INFO and up
    so a long run shows its progress without the details.
    Libraries such as Docling log INFO and up to both.
    The service's own loggers are named "<service>.<module>".
    An error nothing catches is logged too, with its traceback.
    Every line has the id of its HTTP request, or - outside a request.
    """
    LOGS_DIR.mkdir(exist_ok=True)

    file = logging.FileHandler(LOGS_DIR / f"{service}.log", encoding="utf-8")
    file.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    # On the handlers, so the lines of libraries get the id too
    for handler in (file, console):
        handler.addFilter(with_request_id)

    logging.basicConfig(
        level=logging.INFO,
        format=FORMAT,
        handlers=[file, console],
    )
    # Libraries stay at INFO, their DEBUG would flood the file
    logging.getLogger(service).setLevel(logging.DEBUG)

    sys.excepthook = log_uncaught


def with_request_id(record: logging.LogRecord) -> bool:
    """Gives every log line the id of the request it belongs to."""
    record.request_id = request_id.get()
    return True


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
