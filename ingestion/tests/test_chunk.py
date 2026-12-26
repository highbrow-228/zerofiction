# Standard library imports
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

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

Cover page of the annual report of the company for fiscal 2022

<!-- page 2 -->

## Balance Sheet

In millions

| Item | 2022 |
| - | - |
| Cash | 1,000 |
| Debt | 500 |

<!-- page 3 -->

Notes to the financial statements follow on this page and on the pages
after it, one note for each line of the balance sheet

{LONG}

<!-- page 4 -->

First note on how revenue is recognized

Second note on leases

<!-- page 5 -->

- 35 -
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


def test_page_number_alone_is_dropped() -> None:
    assert all("- 35 -" not in chunk.text for chunk in chunk_report())


def test_text_merges_within_page_up_to_size() -> None:
    texts = [chunk for chunk in chunk_report() if chunk.kind == BlockKind.TEXT]
    assert texts[0].text.startswith("Cover page")
    assert texts[1].text.startswith("Notes to the financial statements")
    assert texts[-1].text == (
        "First note on how revenue is recognized\n\nSecond note on leases"
    )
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

    with pytest.raises(SystemExit) as stopped:
        chunker.run()
    assert stopped.value.code == 1
    assert (tmp_path / "chunks" / "b.jsonl").exists()
    assert "a: failed" in caplog.text
    assert "ValueError: broken report" in caplog.text


def block(
    text: str,
    kind: BlockKind = BlockKind.TEXT,
    section: Optional[str] = None,
) -> Block:
    return Block(page=0, section=section, kind=kind, text=text)


def test_full_chunk_is_closed_and_keeps_its_first_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two texts of 3 tokens and the blank line of 1 fill a chunk exactly
    monkeypatch.setattr(settings, "chunk_size", 7)
    blocks = [
        block("one two three", section="Cash"),
        block("four five six", section="Debt"),
        block("one two three", section="Sales"),
        block("four five six", section="Taxes"),
    ]

    chunks = Chunker().split("report", blocks)

    assert [(chunk.section, chunk.text) for chunk in chunks] == [
        ("Cash", "one two three\n\nfour five six"),
        ("Sales", "one two three\n\nfour five six"),
    ]


@pytest.mark.parametrize(
    ("caption_size", "caption"),
    [
        # Each text has 3 tokens, so only the last one fits
        (3, ["four five six"]),
        # Everything fits, but the text before the heading stays apart
        (100, ["## Cash", "four five six"]),
    ],
)
def test_caption_stops_at_its_size_or_after_a_heading(
    monkeypatch: pytest.MonkeyPatch,
    caption_size: int,
    caption: list[str],
) -> None:
    monkeypatch.setattr(settings, "caption_size", caption_size)
    table = "| Cash | 1,000 |"
    blocks = [
        block("one two three"),
        *(block(text) for text in caption),
        block(table, kind=BlockKind.TABLE),
    ]

    chunks = Chunker().split("report", blocks)

    assert [chunk.text for chunk in chunks] == [
        "one two three",
        "\n\n".join([*caption, table]),
    ]


@pytest.mark.parametrize(
    ("text", "kept"),
    [("Page 35", []), ("None were issued", ["None were issued"])],
)
def test_only_a_chunk_of_two_words_or_fewer_is_noise(
    text: str,
    kept: list[str],
) -> None:
    chunks = Chunker().split("report", [block(text)])
    assert [chunk.text for chunk in chunks] == kept
