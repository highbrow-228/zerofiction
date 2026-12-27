# Standard library imports
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Third-party imports
import numpy as np
import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from qdrant_client import QdrantClient


# The parser and the embedding model are extras, CI has neither
pytest.importorskip("docling")
pytest.importorskip("sentence_transformers")

# Third-party imports
from docling.datamodel.base_models import ConversionStatus  # noqa: E402

# Local imports
from ingestion import parse  # noqa: E402
from ingestion.api import endpoints as ingestion_api  # noqa: E402
from ingestion.api.jobs import JobQueue  # noqa: E402
from ingestion.api.pipeline import DocumentPipeline  # noqa: E402
from ingestion.contextual import describer  # noqa: E402
from ingestion.indexing import embedder, store  # noqa: E402
from llm.testing import FakeLLM  # noqa: E402
from rag_agent.api.endpoints import app as search_app  # noqa: E402
from rag_agent.api.search_service import SearchService  # noqa: E402
from rag_agent.reranker import Reranker  # noqa: E402
from rag_agent.retriever import HybridRetriever  # noqa: E402


def pdf(cover: str, net_sales: str, table_page: int) -> bytes:
    """A PDF for FakeDocling, table_page is counted from one."""
    return f"%PDF|{cover}|{net_sales}|{table_page}".encode()


def report(cover: str, net_sales: str, table_page: int) -> DoclingDocument:
    """A cover, blank pages, then a page with a table between texts."""
    doc = DoclingDocument(name="report")
    for page_no in range(1, table_page + 1):
        doc.add_page(page_no=page_no, size=Size(width=1, height=1))

    def prov(page_no: int) -> ProvenanceItem:
        return ProvenanceItem(
            page_no=page_no,
            bbox=BoundingBox(l=0, t=0, r=1, b=1),
            charspan=(0, 0),
        )

    rows = [["In millions", "Total"], ["Net sales", net_sales]]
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
    doc.add_text(label=DocItemLabel.TEXT, text=cover, prov=prov(1))
    doc.add_heading(text="Statement of Income", prov=prov(table_page))
    doc.add_table(
        data=TableData(table_cells=cells, num_rows=2, num_cols=2),
        prov=prov(table_page),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Demand was strong in every region",
        prov=prov(table_page),
    )
    return doc


class FakeDocling:
    """Stands in for DocumentConverter, reads what pdf() wrote."""

    def __init__(self, **options: Any) -> None:
        pass

    def convert(self, path: Path) -> SimpleNamespace:
        _, cover, net_sales, table_page = path.read_text().split("|")
        return SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            errors=[],
            document=report(cover, net_sales, int(table_page)),
        )


class SameVectorModel:
    """Stands in for bge-m3, all texts are equally close to a question."""

    def __init__(self, name: str, **options: Any) -> None:
        self.max_seq_length = 0

    def get_embedding_dimension(self) -> int:
        return 2

    def tokenizer(self, texts: list[str], **options: Any) -> dict[str, list]:
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts: list[str], **options: Any) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts])


class SharedWordsModel:
    """Stands in for the cross-encoder, counts words of the question."""

    def predict(
        self, pairs: list[tuple[str, str]], **options: Any
    ) -> list[float]:
        return [
            sum(word in text for word in question.split())
            / len(question.split())
            for question, text in pairs
        ]


COVERS = {
    "3M annual report 2018": (
        '{"organization": "3M", "document_type": "10-K annual report",'
        ' "fiscal_year": 2018, "quarter": null}'
    ),
    "Best Buy annual report 2023": (
        '{"organization": "Best Buy", "document_type": "10-K annual report",'
        ' "fiscal_year": 2023, "quarter": null}'
    ),
}


def answer(system: str, user: str) -> str:
    """Metadata by the cover, or the same context line for any chunk."""
    if "<fragment>" in user:
        return "[Other] fragment of a filing"
    [metadata] = [COVERS[cover] for cover in COVERS if cover in user]
    return metadata


@pytest.fixture
def ingestion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """The ingestion API with its real pipeline, writes into tmp_path."""
    # All data folders are relative to the working directory
    monkeypatch.chdir(tmp_path)
    memory = QdrantClient(":memory:")
    monkeypatch.setattr(parse, "DocumentConverter", FakeDocling)
    monkeypatch.setattr(embedder, "SentenceTransformer", SameVectorModel)
    monkeypatch.setattr(store, "QdrantClient", lambda **options: memory)
    monkeypatch.setattr(describer, "LLMClient", lambda: FakeLLM(answer))
    monkeypatch.setattr(ingestion_api, "queue", JobQueue())
    monkeypatch.setattr(
        search_app.state,
        "service",
        SearchService(
            HybridRetriever(MockEmbedding(embed_dim=2), 30, memory),
            Reranker(model=SharedWordsModel(), batch_size=1),
        ),
        raising=False,
    )
    return TestClient(ingestion_api.app)


def send(ingestion: TestClient, name: str, content: bytes) -> dict:
    """Uploads the PDF and returns its job once it has ended."""
    response = ingestion.post(
        "/documents",
        files={"file": (name, content, "application/pdf")},
    )
    assert response.status_code == 202
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = ingestion.get(f"/documents/{response.json()['id']}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise TimeoutError(name)


def search(question: str) -> list[dict]:
    response = TestClient(search_app).post(
        "/search", data={"question": question}
    )
    assert response.status_code == 200
    return response.json()


def source(hit: dict) -> tuple[str, int, str, int]:
    return (
        hit["doc_name"],
        hit["page"],
        hit["organization"],
        hit["fiscal_year"],
    )


def test_uploaded_number_is_found_with_its_source(
    ingestion: TestClient,
) -> None:
    mmm = send(
        ingestion,
        "3M_2018_10K.pdf",
        pdf("3M annual report 2018", "32,765", table_page=4),
    )
    best_buy = send(
        ingestion,
        "BESTBUY_2023_10K.pdf",
        pdf("Best Buy annual report 2023", "46,298", table_page=2),
    )

    # The cover, the table with its heading, the text after the table
    assert (mmm["status"], mmm["chunks"]) == ("done", 3)
    assert (best_buy["status"], best_buy["chunks"]) == ("done", 3)

    hits = search("3M Net sales")
    assert "| Net sales | 32,765 |" in hits[0]["text"]
    # Page 4 of the PDF is page 3 when counted from zero
    assert source(hits[0]) == ("3M_2018_10K", 3, "3M", 2018)
    assert len(hits) == 6

    hits = search("Best Buy Net sales")
    assert "| Net sales | 46,298 |" in hits[0]["text"]
    assert source(hits[0]) == ("BESTBUY_2023_10K", 1, "Best Buy", 2023)


def test_pdf_sent_again_replaces_the_old_number(
    ingestion: TestClient,
) -> None:
    cover = "3M annual report 2018"
    send(ingestion, "3M_2018_10K.pdf", pdf(cover, "32,765", table_page=4))
    assert "| Net sales | 32,765 |" in search("Net sales")[0]["text"]

    job = send(
        ingestion, "3M_2018_10K.pdf", pdf(cover, "31,900", table_page=3)
    )

    assert (job["status"], job["chunks"]) == ("done", 3)
    hits = search("Net sales")
    assert "| Net sales | 31,900 |" in hits[0]["text"]
    assert source(hits[0]) == ("3M_2018_10K", 2, "3M", 2018)
    # Every stored chunk is among the hits, so the old number is gone
    assert len(hits) == 3
    assert not any("32,765" in hit["text"] for hit in hits)


def add_to_corpus(name: str, content: bytes) -> None:
    """Puts a PDF where the download leaves the reports."""
    folder = Path("data/financebench/pdfs")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content)


def test_corpus_goes_through_the_steps_and_becomes_searchable(
    ingestion: TestClient,
) -> None:
    add_to_corpus(
        "3M_2018_10K.pdf",
        pdf("3M annual report 2018", "32,765", table_page=4),
    )
    add_to_corpus(
        "BESTBUY_2023_10K.pdf",
        pdf("Best Buy annual report 2023", "46,298", table_page=2),
    )
    steps: list[tuple[str, int, int, int]] = []

    def step(status: str) -> None:
        """Notes the step and the files that the steps before it left."""
        steps.append(
            (
                status,
                len(list(Path("data/parsed").glob("*.md"))),
                len(list(Path("data/chunks").glob("*.jsonl"))),
                len(list(Path("data/context").glob("*.jsonl"))),
            )
        )

    chunks = DocumentPipeline().index_corpus(step)

    # The cover, the table and the text after it, in two reports
    assert chunks == 6
    assert steps == [
        ("parsing", 0, 0, 0),
        ("chunking", 2, 0, 0),
        ("describing", 2, 2, 0),
        ("indexing", 2, 2, 2),
    ]
    hits = search("Best Buy Net sales")
    assert "| Net sales | 46,298 |" in hits[0]["text"]
    assert source(hits[0]) == ("BESTBUY_2023_10K", 1, "Best Buy", 2023)


def test_recall_after_an_index_uses_the_model_already_loaded(
    ingestion: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    def load(name: str, **options: Any) -> SameVectorModel:
        loaded.append(name)
        return SameVectorModel(name)

    monkeypatch.setattr(embedder, "SentenceTransformer", load)
    add_to_corpus(
        "3M_2018_10K.pdf",
        pdf("3M annual report 2018", "32,765", table_page=4),
    )
    golden = Path("evals/datasets/golden_a/dev.jsonl")
    golden.parent.mkdir(parents=True)
    golden.write_text(
        '{"question": "Net sales",'
        ' "evidence": [{"doc_name": "3M_2018_10K", "page": 3}]}\n'
    )
    pipeline = DocumentPipeline()
    pipeline.index_corpus(lambda status: None)

    metrics = pipeline.recall()

    assert metrics["bm25"] == {
        "MRR": 1.0,
        "Recall@1": 1.0,
        "Recall@5": 1.0,
        "Recall@10": 1.0,
    }
    assert len(loaded) == 1
