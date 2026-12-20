# Standard library imports
import re
from collections.abc import Iterator
from typing import Optional

# Local imports
from ingestion.markdown.table import MarkdownTable
from ingestion.models import Block, BlockKind


# MarkdownWriter opens every page with this mark
PAGE_MARK = re.compile(r"<!-- page (\d+) -->")


class MarkdownReader:
    """Reads the blocks of a report's Markdown in reading order.

    A block is a paragraph, a list, a heading or a table
    MarkdownWriter puts a blank line between two blocks
    """

    def __init__(self, markdown: str) -> None:
        self.markdown = markdown

    def read(self) -> Iterator[Block]:
        page = 0
        section: Optional[str] = None

        for text in self.markdown.split("\n\n"):
            text = text.strip()
            if not text:
                continue

            # FinanceBench counts pages from zero, the marks from one
            mark = PAGE_MARK.fullmatch(text)
            if mark:
                page = int(mark[1]) - 1
                continue

            # A heading opens its own section
            if text.startswith("#"):
                section = text.lstrip("#").strip()

            yield Block(
                page=page,
                section=section,
                kind=(
                    BlockKind.TABLE
                    if MarkdownTable.is_table(text)
                    else BlockKind.TEXT
                ),
                text=text,
            )
