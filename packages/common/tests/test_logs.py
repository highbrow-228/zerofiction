# Standard library imports
import logging
import sys
from collections.abc import Iterator
from contextvars import copy_context
from io import StringIO
from pathlib import Path

# Third-party imports
import pytest

# Local imports
from common.logs import request_id, setup_logging


@pytest.fixture
def log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Path, StringIO]]:
    """The log file and the console of a service with setup_logging."""
    console = StringIO()
    root = logging.getLogger()
    service = logging.getLogger("demo")
    levels = root.level, service.level
    monkeypatch.chdir(tmp_path)
    # setup_logging replaces the hook, monkeypatch puts it back
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    with monkeypatch.context() as patch:
        # The handlers of pytest would turn basicConfig off
        patch.setattr(root, "handlers", [])
        # pytest closes its own stderr before the test runs
        patch.setattr(sys, "stderr", console)
        setup_logging("demo")
        added = root.handlers
    for handler in added:
        root.addHandler(handler)

    yield tmp_path / "logs" / "demo.log", console

    for handler in added:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(levels[0])
    service.setLevel(levels[1])


def test_file_and_console_show_the_request_id_or_a_dash(
    log: tuple[Path, StringIO],
) -> None:
    def handle_request() -> None:
        request_id.set("req-42")
        # Not a logger of the service, as the lines of libraries
        logging.getLogger("library").info("inside")

    copy_context().run(handle_request)
    logging.getLogger("demo.module").info("outside")

    file, console = log
    for output in (file.read_text(), console.getvalue()):
        [inside, outside] = output.splitlines()
        assert "[req-42]" in inside
        assert "inside" in inside
        assert "[-]" in outside
        assert "outside" in outside
