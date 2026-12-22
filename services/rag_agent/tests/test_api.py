# Third-party imports
import pytest
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from qdrant_client import QdrantClient

# Local imports
from ingestion.indexing.store import ChunkStore
from ingestion.models import BlockKind, ContextChunk
from rag_agent.api.endpoints import app
from rag_agent.api.service import SearchService
from rag_agent.retriever import HybridRetriever


@pytest.fixture
def store() -> ChunkStore:
    return ChunkStore(QdrantClient(":memory:"))


@pytest.fixture
def http(store: ChunkStore) -> TestClient:
    app.state.service = SearchService(
        HybridRetriever(MockEmbedding(embed_dim=2), store.client)
    )
    return TestClient(app)


def test_search_returns_the_chunk_with_its_source(
    http: TestClient,
    store: ChunkStore,
) -> None:
    chunk = ContextChunk(
        doc_name="3M_2018_10K",
        page=55,
        section="Income statement",
        kind=BlockKind.TABLE,
        text="| Net sales | 32,765 |",
        organization="3M",
        document_type="10-K annual report",
        fiscal_year=2018,
        context="[Table] net sales",
        embed_text="3M\n\n[Table] net sales\n\n| Net sales | 32,765 |",
    )
    store.ensure(size=2)
    store.replace("3M_2018_10K", [chunk], [[1.0, 1.0]])

    response = http.post("/search", json={"question": "net sales"})

    assert response.status_code == 200
    [hit] = response.json()
    assert hit.pop("score") > 0
    assert hit == chunk.model_dump(mode="json", exclude={"embed_text"})


def test_empty_question_is_refused(http: TestClient) -> None:
    assert http.post("/search", json={"question": ""}).status_code == 422


def test_qdrant_down_is_503() -> None:
    # Nothing listens on port 1
    app.state.service = SearchService(
        HybridRetriever(
            MockEmbedding(embed_dim=2),
            QdrantClient(url="http://127.0.0.1:1", check_compatibility=False),
        )
    )
    response = TestClient(app).post("/search", json={"question": "sales"})
    assert response.status_code == 503
