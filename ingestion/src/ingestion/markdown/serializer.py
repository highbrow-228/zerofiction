# Standard library imports
from typing import Any, override

# Third-party imports
from docling_core.transforms.serializer.base import (
    BaseDocSerializer,
    SerializationResult,
)
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument, TableItem


class TableSerializer(MarkdownTableSerializer):
    """Writes a table row by row as it is in the PDF.

    Docling joins all header rows into one
    so that 2018 over Net Sales becomes "2018 - Net Sales"
    here every header row stays as it is
    """

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        # Items of other pages are excluded
        if item.self_ref in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result()

        parts = [
            doc_serializer.serialize_captions(item=item, **kwargs),
            create_ser_result(text=self.write_table(item), span_source=item),
            doc_serializer.serialize_footnotes(item=item, **kwargs),
        ]

        parts = [part for part in parts if part.text]

        return create_ser_result(
            text="\n\n".join(part.text for part in parts),
            span_source=parts,
        )

    @staticmethod
    def write_table(table: TableItem) -> str:
        lines = []
        # Top left corners of the merged cells already written
        written: set[tuple[int, int]] = set()

        for row in table.data.grid:
            cells = []
            for cell in row:
                # A merged cell is written once
                # the other places it covers stay empty
                corner = (cell.start_row_offset_idx, cell.start_col_offset_idx)

                if corner in written:
                    cells.append("")
                else:
                    text = cell.text.replace("\n", " ").replace("|", "\\|")
                    cells.append(text.strip())

                written.add(corner)

            lines.append("| " + " | ".join(cells) + " |")

        if not lines:
            return ""

        # Markdown has a single header row
        # so the other header rows come after the separator
        separator = "| " + " | ".join(["-"] * table.data.num_cols) + " |"
        lines.insert(1, separator)
        return "\n".join(lines)
