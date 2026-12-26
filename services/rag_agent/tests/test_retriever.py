# Third-party imports
import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import MetadataMode
from qdrant_client import QdrantClient

# Local imports
from ingestion.indexing.store import ChunkStore
from ingestion.models import BlockKind, ContextChunk
from rag_agent.config import settings
from rag_agent.retriever import HybridRetriever


def chunk(page: int, text: str) -> ContextChunk:
    return ContextChunk(
        doc_name="3M_2018_10K",
        page=page,
        section=None,
        kind=BlockKind.TEXT,
        text=text,
        organization="3M",
        document_type="10-K annual report",
        fiscal_year=2018,
        context="[Note] topics",
        embed_text=f"3M\n\n[Note] topics\n\n{text}",
    )


@pytest.fixture
def retriever() -> HybridRetriever:
    """Searches a collection the ingestion itself created."""
    store = ChunkStore(QdrantClient(":memory:"))
    store.ensure(size=2)
    store.replace(
        "3M_2018_10K",
        [
            chunk(0, "net sales grew"),
            chunk(1, "goodwill impairment"),
            chunk(2, "legal matters"),
        ],
        # MockEmbedding gives [0.5, 0.5], so page 0 is the closest
        [[1.0, 1.0], [-1.0, -1.0], [1.0, 0.0]],
    )
    return HybridRetriever(MockEmbedding(embed_dim=2), 3, store.client)


@pytest.mark.parametrize(
    ("dense_weight", "pages"),
    [(5.0, [0, 1]), (0.2, [1, 0])],
)
def test_weight_decides_between_dense_and_bm25(
    retriever: HybridRetriever,
    monkeypatch: pytest.MonkeyPatch,
    dense_weight: float,
    pages: list[int],
) -> None:
    # Each search gives its best chunk only: dense page 0, BM25 page 1
    monkeypatch.setattr(settings, "prefetch", 1)
    monkeypatch.setattr(settings, "dense_weight", dense_weight)

    hits = retriever.retrieve("goodwill")
    assert [hit.node.metadata["page"] for hit in hits] == pages


def test_only_the_best_candidates_are_returned(
    retriever: HybridRetriever,
) -> None:
    retriever.candidates = 2
    # No chunk has the word, so only dense search ranks them
    hits = retriever.retrieve("revenue")
    assert [hit.node.metadata["page"] for hit in hits] == [0, 2]


def test_node_keeps_the_source_apart_from_the_llm_context(
    retriever: HybridRetriever,
) -> None:
    node = retriever.retrieve("sales")[0].node

    assert node.text == "net sales grew"
    assert node.metadata["doc_name"] == "3M_2018_10K"
    assert node.metadata["fiscal_year"] == 2018
    assert "[Note]" not in node.get_content(MetadataMode.LLM)


def test_equal_scores_are_ordered_by_id(
    retriever: HybridRetriever,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Dense search gives page 1 only and BM25 page 0 only, a tie
    ChunkStore(retriever.client).replace(
        "3M_2018_10K",
        [chunk(0, "net sales grew"), chunk(1, "goodwill impairment")],
        [[1.0, 0.0], [1.0, 1.0]],
    )
    monkeypatch.setattr(settings, "prefetch", 1)
    monkeypatch.setattr(settings, "dense_weight", 1.0)

    hits = retriever.retrieve("sales")

    # The ids of pages 0 and 1 start with 54fc and e25c
    assert hits[0].score == hits[1].score
    assert [hit.node.metadata["page"] for hit in hits] == [0, 1]


def test_every_candidate_is_found_when_there_are_many() -> None:
    store = ChunkStore(QdrantClient(":memory:"))
    store.ensure(size=2)
    store.replace(
        "3M_2018_10K",
        [chunk(page, "net sales") for page in range(30)],
        [[1.0, 1.0]] * 30,
    )
    retriever = HybridRetriever(MockEmbedding(embed_dim=2), 30, store.client)
    hits = retriever.retrieve("sales")
    # The answer has up to 30 chunks, a Qdrant query gives 10 by default
    assert sorted(hit.node.metadata["page"] for hit in hits) == list(range(30))
