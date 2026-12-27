# Standard library imports
from io import BytesIO
from pathlib import Path
from urllib.error import URLError

# Third-party imports
import pytest

# Local imports
from ingestion import download


# Two questions refer to the same report
QUESTIONS = b"""{"doc_name": "BESTBUY_2023_10K"}
{"doc_name": "3M_2018_10K"}
{"doc_name": "3M_2018_10K"}
"""

FILES = {
    "financebench_open_source.jsonl": QUESTIONS,
    "3M_2018_10K.pdf": b"%PDF 3M",
    "BESTBUY_2023_10K.pdf": b"%PDF Best Buy",
}


class FakeGitHub:
    """Stands in for urlopen, serves FILES by the last part of the URL."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.down: set[str] = set()

    def __call__(self, url: str, timeout: float) -> BytesIO:
        name = url.rsplit("/", 1)[-1]
        self.asked.append(name)
        if name in self.down:
            raise URLError("connection lost")
        return BytesIO(FILES[name])


@pytest.fixture
def github(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    # The data folder is relative to the working directory
    monkeypatch.chdir(tmp_path)
    fake = FakeGitHub()
    monkeypatch.setattr(download, "urlopen", fake)
    return fake


def saved_pdfs() -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in Path("data/financebench/pdfs").iterdir()
    }


def test_each_report_of_the_questions_is_saved_and_counted_once(
    github: FakeGitHub,
) -> None:
    assert download.download() == 2
    assert saved_pdfs() == {
        "3M_2018_10K.pdf": b"%PDF 3M",
        "BESTBUY_2023_10K.pdf": b"%PDF Best Buy",
    }


def test_download_after_a_lost_connection_gets_only_what_is_missing(
    github: FakeGitHub,
) -> None:
    github.down = {"BESTBUY_2023_10K.pdf"}
    with pytest.raises(URLError, match="connection lost"):
        download.download()
    github.down = set()
    github.asked = []

    assert download.download() == 2

    assert github.asked == ["BESTBUY_2023_10K.pdf"]
    assert saved_pdfs() == {
        "3M_2018_10K.pdf": b"%PDF 3M",
        "BESTBUY_2023_10K.pdf": b"%PDF Best Buy",
    }
