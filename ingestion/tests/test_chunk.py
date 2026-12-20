# Standard library imports
from collections.abc import Iterable
from pathlib import Path

# Third-party imports
import pytest
import tiktoken

# Local imports
from ingestion import chunk
from ingestion.chunking.chunker import Chunker
from ingestion.chunking.reader import MarkdownReader
from ingestion.config import settings
from ingestion.models import Block, BlockKind, Chunk


# About 1.5 chunks of text in one paragraph
LONG = "word " * (settings.chunk_size * 3 // 2)

REPORT = f"""<!-- page 1 -->

Cover page

<!-- page 2 -->

## Balance Sheet

In millions

| Item | 2022 |
| - | - |
| Cash | 1,000 |
| Debt | 500 |

<!-- page 3 -->

Notes follow

{LONG}

<!-- page 4 -->

First note

Second note
"""


def chunk_report() -> list[Chunk]:
    return Chunker().split("report", MarkdownReader(REPORT).read())


def test_pages_count_from_zero() -> None:
    assert [chunk.page for chunk in chunk_report()] == [0, 1, 2, 2, 2, 3]


def test_table_is_one_chunk_with_its_caption() -> None:
    tables = [
        chunk for chunk in chunk_report() if chunk.kind == BlockKind.TABLE
    ]
    assert len(tables) == 1
    assert tables[0].section == "Balance Sheet"
    assert tables[0].text.startswith("## Balance Sheet\n\nIn millions\n\n|")
    assert tables[0].text.endswith("| Debt | 500 |")


def test_text_merges_within_page_up_to_size() -> None:
    texts = [chunk for chunk in chunk_report() if chunk.kind == BlockKind.TEXT]
    assert texts[0].text == "Cover page"
    assert texts[1].text == "Notes follow"
    assert texts[-1].text == "First note\n\nSecond note"
    encoding = tiktoken.get_encoding(settings.tokenizer)
    assert all(
        len(encoding.encode(chunk.text)) <= settings.chunk_size
        for chunk in texts
    )


def test_failed_report_is_logged_and_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    for name in ["a", "b"]:
        (tmp_path / f"{name}.md").write_text(REPORT, encoding="utf-8")
    monkeypatch.setattr(chunk, "PARSED_DIR", tmp_path)
    monkeypatch.setattr(chunk, "CHUNKS_DIR", tmp_path / "chunks")

    chunker = chunk.ReportChunker()
    real = chunker.chunker.split

    def split(doc_name: str, blocks: Iterable[Block]) -> list[Chunk]:
        if doc_name == "a":
            raise ValueError("broken report")
        return real(doc_name, blocks)

    monkeypatch.setattr(chunker.chunker, "split", split)

    with pytest.raises(SystemExit):
        chunker.run()
    assert (tmp_path / "chunks" / "b.jsonl").exists()
    assert "a: failed" in caplog.text
    assert "ValueError: broken report" in caplog.text
