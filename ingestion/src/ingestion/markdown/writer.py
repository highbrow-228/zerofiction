# Standard library imports
import logging
from typing import Optional

# Third-party imports
from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer,
    MarkdownParams,
)
from docling_core.types.doc import DoclingDocument

# Local imports
from ingestion.markdown.serializer import TableSerializer
from ingestion.markdown.table import MarkdownTable


# Opens every page, numbered from one as in a PDF viewer
PAGE_MARK = "<!-- page {} -->"

logger = logging.getLogger(__name__)


class MarkdownWriter:
    """Writes a report page by page.

    For every page it
    1. gets the page's text and tables from Docling
    2. drops a running header Docling missed
    3. joins a table that a page break split
    """

    def __init__(self, doc: DoclingDocument) -> None:
        self.doc: DoclingDocument = doc

        # Serializes one page per call
        self.serializer = MarkdownDocSerializer(
            doc=doc,
            table_serializer=TableSerializer(),
            params=MarkdownParams(
                # Docling sometimes takes a whole table page for a picture
                # its text then sits inside the picture
                traverse_pictures=True,
                escape_html=False,
                escape_underscores=False,
                image_placeholder="",
            ),
        )

        # Page marks, texts and tables in reading order
        self.blocks: list[str | MarkdownTable] = []

        # The last text or table written
        self.last: Optional[str | MarkdownTable] = None

        # The text that opened the page before
        self.top: Optional[str] = None

    def write(self) -> str:
        for page_no in range(1, self.doc.num_pages() + 1):
            blocks = self.read_page(page_no)
            if not blocks:
                logger.debug(f"{self.doc.name} page {page_no}: no text")

            self.drop_running_header(page_no, blocks)
            self.join_split_table(page_no, blocks)

            self.blocks.append(PAGE_MARK.format(page_no))
            self.blocks += blocks

            if blocks:
                self.last = blocks[-1]

        return "\n\n".join(str(block) for block in self.blocks) + "\n"

    def read_page(self, page_no: int) -> list[str | MarkdownTable]:
        text = self.serializer.serialize(pages={page_no}).text

        blocks = [block.strip() for block in text.split("\n\n")]

        return [
            MarkdownTable(block) if MarkdownTable.is_table(block) else block
            for block in blocks
            if block
        ]

    def drop_running_header(self, page_no: int, blocks: list) -> None:
        """Drops a text that opened the page before too.

        Docling misses some running headers
        such as a link back to the contents on every page
        """
        opening = blocks[0] if blocks and isinstance(blocks[0], str) else None

        if opening is not None and opening == self.top:
            blocks.pop(0)
            logger.debug(
                f"{self.doc.name} page {page_no}:"
                f" dropped the running header {opening[:60]!r}"
            )

        self.top = opening

    def join_split_table(self, page_no: int, blocks: list) -> None:
        """Joins a table that opens the page to the table before.

        The joined table stays under the page where it starts
        """
        if (
            blocks
            and isinstance(blocks[0], MarkdownTable)
            and isinstance(self.last, MarkdownTable)
            and blocks[0].columns == self.last.columns
        ):
            self.last.append(blocks.pop(0))
            logger.debug(
                f"{self.doc.name} page {page_no}:"
                f" joined the table to the one before"
            )
