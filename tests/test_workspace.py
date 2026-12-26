# Standard library imports
from importlib import import_module

# Third-party imports
import pytest


@pytest.mark.parametrize(
    "package",
    [
        "common",
        "llm",
        "api",
        "rag_agent",
        "mcp_server",
        "ui",
        "ingestion",
    ],
)
def test_package_is_importable(package):
    # __file__ is None for a namespace package, i.e. a bare folder that is not installed.
    assert import_module(package).__file__
