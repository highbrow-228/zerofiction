# Standard library imports
from pathlib import Path

# Third-party imports
import pytest

# Local imports
from ingestion import contextualize
from ingestion.config import settings
from ingestion.contextual.describer import report_header
from ingestion.enums import BlockKind
from ingestion.errors import ReportsFailed
from ingestion.models import Chunk, ContextChunk, DocMeta


REPORT = """<!-- page 1 -->

Cover page

<!-- page 2 -->

Revenue grew
"""


class FakeDescriber:
    """Answers like the LLM, without vLLM."""

    def __init__(self) -> None:
        self.pages: list[str] = []
        self.first_pages: list[str] = []

    async def metadata(self, first_pages: str) -> DocMeta:
        self.first_pages.append(first_pages)
        return DocMeta(
            organization="3M",
            document_type="10-K annual report",
            fiscal_year=2018,
        )

    async def context(self, header: str, page: str, fragment: str) -> str:
        self.pages.append(page)
        return f"[Note] {fragment}"


@pytest.mark.parametrize(
    "meta, header",
    [
        (
            DocMeta(organization="3M", document_type="10-K", fiscal_year=2018),
            "3M 10-K, fiscal year 2018",
        ),
        (
            DocMeta(
                organization="MGM",
                document_type="10-Q",
                fiscal_year=2023,
                quarter=2,
            ),
            "MGM 10-Q, fiscal 2023 Q2",
        ),
        (
            DocMeta(organization="Acme", document_type="contract"),
            "Acme contract",
        ),
    ],
)
def test_report_header(meta: DocMeta, header: str) -> None:
    assert report_header(meta) == header


def test_chunks_get_metadata_context_and_embed_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    chunks = [
        Chunk(
            doc_name="report",
            page=0,
            section=None,
            kind=BlockKind.TEXT,
            text="Cover page",
        ),
        Chunk(
            doc_name="report",
            page=1,
            section=None,
            kind=BlockKind.TEXT,
            text="Revenue grew",
        ),
    ]
    (tmp_path / "chunks").mkdir()
    (tmp_path / "chunks" / "report.jsonl").write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in chunks),
        encoding="utf-8",
    )
    monkeypatch.setattr(contextualize, "PARSED_DIR", tmp_path)
    monkeypatch.setattr(contextualize, "CHUNKS_DIR", tmp_path / "chunks")
    monkeypatch.setattr(contextualize, "CONTEXT_DIR", tmp_path / "context")
    describer = FakeDescriber()
    monkeypatch.setattr(contextualize, "Describer", lambda: describer)
    monkeypatch.setattr(settings, "meta_pages", 1)

    contextualize.ReportContextualizer().run()

    out = (tmp_path / "context" / "report.jsonl").read_text(encoding="utf-8")
    described = [
        ContextChunk.model_validate_json(line) for line in out.splitlines()
    ]
    assert described[1].fiscal_year == 2018
    assert described[1].context == "[Note] Revenue grew"
    assert described[1].embed_text == (
        "3M 10-K annual report, fiscal year 2018\n\n"
        "[Note] Revenue grew\n\n"
        "Revenue grew"
    )
    # The metadata comes from the first page only, as meta_pages says
    assert describer.first_pages == ["Cover page"]
    # Each chunk is described with its own page
    assert describer.pages == ["Cover page", "Revenue grew"]

    # A described report is skipped on the next run
    describer.pages = []
    contextualize.ReportContextualizer().run()
    assert describer.pages == []

    # A report chunked differently is described again
    (tmp_path / "chunks" / "report.jsonl").write_text(
        chunks[1].model_dump_json() + "\n", encoding="utf-8"
    )
    contextualize.ReportContextualizer().run()
    assert describer.pages == ["Revenue grew"]


def write_report(folder: Path, name: str, text: str) -> None:
    """Puts a parsed and chunked report of one page into folder."""
    chunk = Chunk(
        doc_name=name,
        page=0,
        section=None,
        kind=BlockKind.TEXT,
        text=text,
    )
    (folder / f"{name}.md").write_text(
        f"<!-- page 1 -->\n\n{text}\n", encoding="utf-8"
    )
    (folder / "chunks").mkdir(exist_ok=True)
    (folder / "chunks" / f"{name}.jsonl").write_text(
        chunk.model_dump_json() + "\n", encoding="utf-8"
    )


class DownDescriber(FakeDescriber):
    """Loses the connection to vLLM on one of the reports."""

    async def context(self, header: str, page: str, fragment: str) -> str:
        if fragment == "Debt fell":
            raise ConnectionError("vLLM is down")
        return await super().context(header, page, fragment)


def test_failed_report_is_skipped_and_described_on_the_next_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_report(tmp_path, "a", "Debt fell")
    write_report(tmp_path, "b", "Revenue grew")
    monkeypatch.setattr(contextualize, "PARSED_DIR", tmp_path)
    monkeypatch.setattr(contextualize, "CHUNKS_DIR", tmp_path / "chunks")
    monkeypatch.setattr(contextualize, "CONTEXT_DIR", tmp_path / "context")

    monkeypatch.setattr(contextualize, "Describer", DownDescriber)
    contextualizer = contextualize.ReportContextualizer()
    with pytest.raises(ReportsFailed, match=r"^1\b.*\ba$"):
        contextualizer.run()
    written = [path.name for path in (tmp_path / "context").iterdir()]
    assert written == ["b.jsonl"]

    describer = FakeDescriber()
    monkeypatch.setattr(contextualize, "Describer", lambda: describer)
    contextualize.ReportContextualizer().run()
    assert describer.pages == ["Debt fell"]


def test_line_separator_inside_a_text_does_not_break_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # JSON keeps U+2028 as it is, a chunk still takes one line of the file
    write_report(tmp_path, "a", "Revenue\u2028grew")
    monkeypatch.setattr(contextualize, "PARSED_DIR", tmp_path)
    monkeypatch.setattr(contextualize, "CHUNKS_DIR", tmp_path / "chunks")
    monkeypatch.setattr(contextualize, "CONTEXT_DIR", tmp_path / "context")
    describer = FakeDescriber()
    monkeypatch.setattr(contextualize, "Describer", lambda: describer)

    contextualize.ReportContextualizer().run()

    assert describer.pages == ["Revenue\u2028grew"]
