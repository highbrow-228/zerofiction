# Third-party imports
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

# Local imports
from ingestion.markdown.writer import MarkdownWriter


def prov(page_no: int) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page_no,
        bbox=BoundingBox(l=0, t=0, r=1, b=1),
        charspan=(0, 0),
    )


def table(rows: list[list[str]]) -> TableData:
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=col,
            end_col_offset_idx=col + 1,
            column_header=row == 0,
        )
        for row, values in enumerate(rows)
        for col, text in enumerate(values)
    ]
    return TableData(
        table_cells=cells,
        num_rows=len(rows),
        num_cols=len(rows[0]),
    )


def make_report(parts: list[list[list[str]]]) -> DoclingDocument:
    """Puts one table part on each page, after a heading."""
    doc = DoclingDocument(name="report")
    doc.add_heading(text="Balance Sheet", prov=prov(1))
    for page_no, rows in enumerate(parts, start=1):
        doc.add_page(page_no=page_no, size=Size(width=1, height=1))
        doc.add_table(data=table(rows), prov=prov(page_no))
    return doc


def test_pages_are_marked() -> None:
    doc = make_report([[["Item", "2022"], ["Cash", "1"]]])
    markdown = MarkdownWriter(doc).write()
    assert markdown.startswith("<!-- page 1 -->\n\n## Balance Sheet\n\n|")


def test_repeated_header_is_dropped() -> None:
    header = ["Item", "2022"]
    doc = make_report([[header, ["Cash", "1"]], [header, ["Debt", "2"]]])
    assert (
        MarkdownWriter(doc)
        .write()
        .endswith(
            "| Item | 2022 |\n"
            "| - | - |\n"
            "| Cash | 1 |\n"
            "| Debt | 2 |\n\n"
            "<!-- page 2 -->\n"
        )
    )


def test_rows_without_header_join_the_table() -> None:
    doc = make_report(
        [
            [["Item", "2022"], ["Cash", "1"]],
            [["Debt", "2"], ["Equity", "3"]],
            [["Total", "6"], ["Note", "-"]],
        ]
    )
    markdown = MarkdownWriter(doc).write()
    assert markdown.count("| - | - |") == 1
    assert "| Cash | 1 |\n| Debt | 2 |\n| Equity | 3 |\n| Total | 6 |" in (
        markdown
    )


def test_other_column_count_starts_a_new_table() -> None:
    doc = make_report([[["Item", "2022"]], [["Item", "2022", "2021"]]])
    assert (
        "<!-- page 2 -->\n\n| Item | 2022 | 2021 |"
        in MarkdownWriter(doc).write()
    )


def test_merged_cells_are_written_once() -> None:
    doc = make_report([[["", "2022", "2022"], ["Item", "Sales", "Income"]]])
    # The year spans both columns of the first row
    cells = doc.tables[0].data.table_cells
    cells[1].end_col_offset_idx = 3
    cells.remove(cells[2])
    assert "| | 2022 | |\n| - | - | - |\n| Item | Sales | Income |" in (
        MarkdownWriter(doc).write().replace("|  |", "| |")
    )


def test_repeated_header_rows_are_dropped() -> None:
    header = [["", "2022", "2021"], ["Item", "Sales", "Sales"]]
    doc = make_report(
        [[*header, ["Cash", "1", "2"]], [*header, ["Debt", "3", "4"]]]
    )
    markdown = MarkdownWriter(doc).write()
    assert markdown.count("| Item | Sales | Sales |") == 1
    assert "| Cash | 1 | 2 |\n| Debt | 3 | 4 |" in markdown


def test_running_header_is_dropped() -> None:
    doc = DoclingDocument(name="report")
    for page_no, rows in enumerate([[["Item", "Page"]], [["Notes", "61"]]]):
        doc.add_page(page_no=page_no + 1, size=Size(width=1, height=1))
        doc.add_heading(text="Table of Contents", prov=prov(page_no + 1))
        doc.add_table(data=table(rows), prov=prov(page_no + 1))
    markdown = MarkdownWriter(doc).write()
    assert markdown.count("Table of Contents") == 1
    assert "| Item | Page |\n| - | - |\n| Notes | 61 |" in markdown


def test_text_between_keeps_tables_apart() -> None:
    doc = make_report([[["Item", "2022"]], [["Item", "2022"]]])
    doc.add_text(label=DocItemLabel.TEXT, text="Notes", prov=prov(1))
    assert MarkdownWriter(doc).write().count("| - | - |") == 2


def test_text_inside_picture_is_kept() -> None:
    doc = DoclingDocument(name="report")
    doc.add_page(page_no=1, size=Size(width=1, height=1))
    picture = doc.add_picture(prov=prov(1))
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Net revenues 3,592,216",
        prov=prov(1),
        parent=picture,
    )
    assert "Net revenues 3,592,216" in MarkdownWriter(doc).write()


def test_row_equal_to_the_one_in_its_place_is_kept() -> None:
    doc = make_report(
        [
            [["Item", "2022"], ["Other", "1"], ["Total", "5"]],
            [["Debt", "2"], ["Other", "1"], ["Total", "3"]],
        ]
    )
    # Only rows repeated from the top are a header
    assert (
        "| Total | 5 |\n| Debt | 2 |\n| Other | 1 |\n| Total | 3 |"
        in MarkdownWriter(doc).write()
    )


def test_running_header_is_dropped_on_every_page() -> None:
    doc = DoclingDocument(name="report")
    for page_no in (1, 2, 3):
        doc.add_page(page_no=page_no, size=Size(width=1, height=1))
        doc.add_heading(text="Table of Contents", prov=prov(page_no))
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=f"Note {page_no}",
            prov=prov(page_no),
        )
    assert MarkdownWriter(doc).write() == (
        "<!-- page 1 -->\n\n## Table of Contents\n\nNote 1\n\n"
        "<!-- page 2 -->\n\nNote 2\n\n"
        "<!-- page 3 -->\n\nNote 3\n"
    )


def test_line_break_and_pipe_stay_inside_their_cell() -> None:
    doc = make_report([[["Item", "2022"], ["Cash\nand | bank", "1"]]])
    assert "| Cash and \\| bank | 1 |\n" in MarkdownWriter(doc).write()
