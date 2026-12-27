# Standard library imports
from pathlib import Path
from typing import Any

# Third-party imports
import numpy as np
import pytest
from qdrant_client import QdrantClient


# The embedding model comes with the embed extra, CI has no torch
pytest.importorskip("sentence_transformers")

# Local imports
from common.config.qdrant import qdrant_settings  # noqa: E402
from ingestion import index  # noqa: E402
from ingestion.enums import BlockKind  # noqa: E402
from ingestion.errors import ReportsFailed  # noqa: E402
from ingestion.indexing import embedder  # noqa: E402
from ingestion.indexing.store import ChunkStore  # noqa: E402
from ingestion.models import ContextChunk  # noqa: E402


class HeaderModel:
    """Stands in for bge-m3, tells texts with a report header from others."""

    def __init__(self, name: str, **options: Any) -> None:
        self.max_seq_length = 0

    def get_embedding_dimension(self) -> int:
        return 2

    def tokenizer(self, texts: list[str], **options: Any) -> dict[str, list]:
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts: list[str], **options: Any) -> np.ndarray:
        if any("Huge table" in text for text in texts):
            raise RuntimeError("CUDA out of memory")
        return np.array(
            [
                [1.0, 0.0] if text.startswith("3M 10-K") else [0.0, 1.0]
                for text in texts
            ]
        )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> QdrantClient:
    """Qdrant in memory, the indexer reads the reports of tmp_path."""
    memory = QdrantClient(":memory:")
    monkeypatch.setattr(index, "CONTEXT_DIR", tmp_path)
    monkeypatch.setattr(index, "ChunkStore", lambda: ChunkStore(memory))
    monkeypatch.setattr(embedder, "SentenceTransformer", HeaderModel)
    return memory


def write_report(folder: Path, name: str, texts: list[str]) -> None:
    """Puts a described report into folder, one chunk per text."""
    chunks = [
        ContextChunk(
            doc_name=name,
            page=0,
            section=None,
            kind=BlockKind.TEXT,
            text=text,
            organization="3M",
            document_type="10-K",
            fiscal_year=2018,
            context="[Note] topics",
            embed_text=f"3M 10-K\n\n[Note] topics\n\n{text}",
        )
        for text in texts
    ]
    (folder / f"{name}.jsonl").write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in chunks),
        encoding="utf-8",
    )


def stored_texts(client: QdrantClient) -> list[tuple[str, str]]:
    """Report and text of every point, sorted."""
    points, _ = client.scroll(qdrant_settings.collection, limit=100)
    return sorted(
        (point.payload["doc_name"], point.payload["text"]) for point in points
    )


def test_every_report_is_stored_with_vectors_of_its_embed_text(
    tmp_path: Path,
    client: QdrantClient,
) -> None:
    write_report(tmp_path, "a", ["Revenue grew", "Debt fell"])
    write_report(tmp_path, "b", ["Cash rose"])

    assert index.ReportIndexer().run() == 3

    assert stored_texts(client) == [
        ("a", "Debt fell"),
        ("a", "Revenue grew"),
        ("b", "Cash rose"),
    ]
    points, _ = client.scroll(
        qdrant_settings.collection, limit=100, with_vectors=True
    )
    # Only embed_text starts with the header, text alone gives [0, 1]
    vectors = [point.vector for point in points]
    assert vectors == [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]


def test_report_indexed_again_replaces_only_its_own_chunks(
    tmp_path: Path,
    client: QdrantClient,
) -> None:
    write_report(tmp_path, "a", ["Revenue grew", "Debt fell"])
    write_report(tmp_path, "b", ["Cash rose"])
    index.ReportIndexer().run()

    write_report(tmp_path, "a", ["Revenue restated"])
    index.ReportIndexer().run()

    assert stored_texts(client) == [
        ("a", "Revenue restated"),
        ("b", "Cash rose"),
    ]


def test_line_separator_inside_a_text_reaches_qdrant_unchanged(
    tmp_path: Path,
    client: QdrantClient,
) -> None:
    # JSON keeps U+2028 as it is, a chunk still takes one line of the file
    write_report(tmp_path, "a", ["Revenue\u2028grew", "Debt fell"])

    index.ReportIndexer().run()

    assert stored_texts(client) == [
        ("a", "Debt fell"),
        ("a", "Revenue\u2028grew"),
    ]


def test_failed_reports_are_skipped_and_named_in_the_error(
    tmp_path: Path,
    client: QdrantClient,
) -> None:
    # A file cut in the middle of a line, then a failure of the model
    (tmp_path / "a.jsonl").write_text('{"doc_name": "a", "pa')
    write_report(tmp_path, "b", ["Huge table"])
    write_report(tmp_path, "c", ["Cash rose"])
    indexer = index.ReportIndexer()

    with pytest.raises(ReportsFailed, match=r"^2\b.*\ba, b$"):
        indexer.run()

    assert stored_texts(client) == [("c", "Cash rose")]
