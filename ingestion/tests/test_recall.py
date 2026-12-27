# Standard library imports
from pathlib import Path

# Third-party imports
import pytest
from qdrant_client import QdrantClient


# The embedding model comes with the embed extra, CI has no torch
pytest.importorskip("sentence_transformers")

# Local imports
from ingestion import recall  # noqa: E402
from ingestion.enums import BlockKind  # noqa: E402
from ingestion.indexing.store import ChunkStore  # noqa: E402
from ingestion.models import ContextChunk  # noqa: E402


# The last question is a trap, no page answers it
GOLDEN = """\
{"question": "goodwill", "evidence": [{"doc_name": "3M", "page": 5}]}
{"question": "dividends", "evidence": [{"doc_name": "3M", "page": 0}, \
{"doc_name": "3M", "page": 11}]}
{"question": "weather", "evidence": []}
"""


class SameVectorEmbedder:
    """Stands in for Embedder, all questions point the same way."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def chunk(doc_name: str, page: int, text: str) -> ContextChunk:
    return ContextChunk(
        doc_name=doc_name,
        page=page,
        section=None,
        kind=BlockKind.TEXT,
        text=text,
        organization=doc_name,
        document_type="10-K",
        fiscal_year=2018,
        context="[Note] topics",
        embed_text=text,
    )


def test_every_mode_gets_its_mean_scores_over_the_answerable_questions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ChunkStore(QdrantClient(":memory:"))
    store.ensure(size=2)
    # Dense search ranks by the second number, the smallest first
    store.replace(
        "3M",
        [
            chunk("3M", 0, "cover"),
            chunk("3M", 0, "contents"),
            chunk("3M", 1, "business"),
            chunk("3M", 2, "risks"),
            chunk("3M", 3, "properties"),
            chunk("3M", 4, "lawsuits"),
            chunk("3M", 5, "goodwill"),
            chunk("3M", 6, "leases"),
            chunk("3M", 7, "taxes"),
            chunk("3M", 8, "pensions"),
            chunk("3M", 9, "segments"),
            chunk("3M", 10, "debt"),
            chunk("3M", 11, "dividends"),
        ],
        [
            [1.0, 0.0],
            [1.0, 0.1],
            [1.0, 0.3],
            [1.0, 0.4],
            [1.0, 0.5],
            [1.0, 0.6],
            [1.0, 0.7],
            [1.0, 0.8],
            [1.0, 0.9],
            [1.0, 1.0],
            [1.0, 1.1],
            [1.0, 1.2],
            [1.0, 1.3],
        ],
    )
    # The same page number in another report is not an answer
    store.replace("BESTBUY", [chunk("BESTBUY", 5, "stores")], [[1.0, 0.2]])
    golden = tmp_path / "dev.jsonl"
    golden.write_text(GOLDEN, encoding="utf-8")
    monkeypatch.setattr(recall, "GOLDEN_DEV", golden)
    monkeypatch.setattr(recall, "ChunkStore", lambda: store)

    metrics = recall.RecallCheck(
        SameVectorEmbedder()  # type: ignore[arg-type]
    ).run()

    assert metrics == {
        # goodwill: its page is 7th
        # dividends: page 0 is 1st, page 11 is 13th
        # MRR is the mean of 1/7 and 1
        "dense": {
            "MRR": 0.571,
            "Recall@1": 0.25,
            "Recall@5": 0.25,
            "Recall@10": 0.75,
        },
        # Only the page with the word is found: 5 and 11
        "bm25": {
            "MRR": 1.0,
            "Recall@1": 0.75,
            "Recall@5": 0.75,
            "Recall@10": 0.75,
        },
        # The page with the word comes first, page 0 comes second
        "hybrid": {
            "MRR": 1.0,
            "Recall@1": 0.75,
            "Recall@5": 1.0,
            "Recall@10": 1.0,
        },
    }
