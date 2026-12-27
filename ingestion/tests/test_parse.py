# Standard library imports
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Third-party imports
import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)


# Docling comes with an extra, CI does not install it
pytest.importorskip("docling")

# Third-party imports
from docling.datamodel.base_models import ConversionStatus  # noqa: E402
from docling.exceptions import ConversionError  # noqa: E402

# Local imports
from ingestion import parse  # noqa: E402
from ingestion.errors import ReportsFailed  # noqa: E402


class FakeDocling:
    """Stands in for DocumentConverter, a PDF is the text of its page."""

    def __init__(self) -> None:
        self.parsed: list[str] = []

    def convert(self, pdf: Path) -> SimpleNamespace:
        self.parsed.append(pdf.stem)
        text = pdf.read_text()
        if text == "broken":
            raise ConversionError("Input document is not valid")

        doc = DoclingDocument(name=pdf.stem)
        doc.add_page(page_no=1, size=Size(width=1, height=1))
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=0, t=0, r=1, b=1),
                charspan=(0, 0),
            ),
        )
        return SimpleNamespace(
            status=ConversionStatus.SUCCESS, errors=[], document=doc
        )


@pytest.fixture
def docling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocling:
    """Docling without models, the parser reads and writes in tmp_path."""
    # All data folders are relative to the working directory
    monkeypatch.chdir(tmp_path)
    Path("data/financebench/pdfs").mkdir(parents=True)
    fake = FakeDocling()
    monkeypatch.setattr(parse, "DocumentConverter", lambda **options: fake)
    return fake


def add_pdf(name: str, text: str) -> None:
    Path(f"data/financebench/pdfs/{name}.pdf").write_text(text)


def markdown() -> dict[str, str]:
    """Every report written so far, by name."""
    return {
        path.stem: path.read_text()
        for path in Path("data/parsed").glob("*.md")
    }


def test_broken_pdf_is_skipped_and_named_in_the_error(
    docling: FakeDocling,
) -> None:
    add_pdf("a", "Net sales 32,765")
    add_pdf("b", "broken")
    add_pdf("c", "Net sales 46,298")
    parser = parse.ReportParser()

    with pytest.raises(ReportsFailed, match=r"^1\b.*\bb$"):
        parser.run()

    assert markdown() == {
        "a": "<!-- page 1 -->\n\nNet sales 32,765\n",
        "c": "<!-- page 1 -->\n\nNet sales 46,298\n",
    }


def test_report_with_markdown_is_left_as_it_is(docling: FakeDocling) -> None:
    add_pdf("a", "Net sales 32,765")
    Path("data/parsed").mkdir(parents=True)
    Path("data/parsed/a.md").write_text("written before")

    parse.ReportParser().run()

    assert docling.parsed == []
    assert markdown() == {"a": "written before"}


def test_deleted_markdown_is_written_from_the_saved_parse(
    docling: FakeDocling,
) -> None:
    add_pdf("a", "Net sales 32,765")
    parse.ReportParser().run()
    Path("data/parsed/a.md").unlink()

    parse.ReportParser().run()

    assert docling.parsed == ["a"]
    assert markdown() == {"a": "<!-- page 1 -->\n\nNet sales 32,765\n"}


def test_report_is_parsed_again_after_a_stop_while_saving_it(
    docling: FakeDocling,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stopped_halfway(
        self: DoclingDocument, filename: Path, **options: Any
    ) -> None:
        Path(filename).write_text('{"schema_name": "Docl')
        raise KeyboardInterrupt

    add_pdf("a", "Net sales 32,765")
    with monkeypatch.context() as patch:
        patch.setattr(DoclingDocument, "save_as_json", stopped_halfway)
        parser = parse.ReportParser()
        with pytest.raises(KeyboardInterrupt):
            parser.run()

    parse.ReportParser().run()

    assert docling.parsed == ["a", "a"]
    assert markdown() == {"a": "<!-- page 1 -->\n\nNet sales 32,765\n"}
