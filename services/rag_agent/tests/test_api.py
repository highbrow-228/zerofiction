# Standard library imports
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError

# Third-party imports
import httpx
import pytest
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from qdrant_client import QdrantClient

# Local imports
from ingestion.indexing.store import ChunkStore
from ingestion.models import BlockKind, ContextChunk
from rag_agent.api.endpoints import app
from rag_agent.api.service import SearchService
from rag_agent.config import settings
from rag_agent.reranker import Reranker
from rag_agent.retriever import HybridRetriever


class LengthModel:
    """Stands in for the cross-encoder, a shorter chunk is better."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        return [1 / len(text) for _, text in pairs]


def net_sales() -> ContextChunk:
    return ContextChunk(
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


@pytest.fixture
def store() -> ChunkStore:
    return ChunkStore(QdrantClient(":memory:"))


@pytest.fixture
def http(store: ChunkStore) -> TestClient:
    app.state.service = SearchService(
        HybridRetriever(MockEmbedding(embed_dim=2), 3, store.client),
        Reranker(model=LengthModel(), batch_size=1),
    )
    return TestClient(app)


def test_search_returns_the_chunk_with_its_source(
    http: TestClient,
    store: ChunkStore,
) -> None:
    chunk = net_sales()
    store.ensure(size=2)
    store.replace("3M_2018_10K", [chunk], [[1.0, 1.0]])

    response = http.post("/search", json={"question": "net sales"})

    assert response.status_code == 200
    [hit] = response.json()
    assert hit.pop("score") > 0
    assert hit == chunk.model_dump(mode="json", exclude={"embed_text"})


def test_answer_is_cut_after_reranking(
    http: TestClient,
    store: ChunkStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        ContextChunk(
            doc_name="3M_2018_10K",
            page=page,
            section=None,
            kind=BlockKind.TEXT,
            text=text,
            organization="3M",
            document_type="10-K annual report",
            fiscal_year=2018,
            context="",
            embed_text=text,
        )
        for page, text in enumerate(["net sales grew a lot", "net sales"])
    ]
    store.ensure(size=2)
    # No chunk has the word "revenue", so only vector search ranks them
    # it puts page 0 first, the reranker puts page 1 first
    store.replace("3M_2018_10K", chunks, [[1.0, 1.0], [1.0, 0.0]])
    monkeypatch.setattr(settings, "top_k", 1)

    [hit] = http.post("/search", json={"question": "revenue"}).json()
    assert hit["page"] == 1


def test_empty_question_is_refused(http: TestClient) -> None:
    assert http.post("/search", json={"question": ""}).status_code == 422


def test_qdrant_down_is_503() -> None:
    # Nothing listens on port 1
    app.state.service = SearchService(
        HybridRetriever(
            MockEmbedding(embed_dim=2),
            3,
            QdrantClient(url="http://127.0.0.1:1", check_compatibility=False),
        ),
        Reranker(model=LengthModel(), batch_size=1),
    )
    response = TestClient(app).post("/search", json={"question": "sales"})
    assert response.status_code == 503


def test_reports_not_indexed_is_503() -> None:
    # Qdrant answers 404 when there is no collection
    def no_collection(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"status": {"error": "Not found"}})

    app.state.service = SearchService(
        HybridRetriever(
            MockEmbedding(embed_dim=2),
            3,
            QdrantClient(
                url="http://127.0.0.1:1",
                check_compatibility=False,
                transport=httpx.MockTransport(no_collection),
            ),
        ),
        Reranker(model=LengthModel(), batch_size=1),
    )
    response = TestClient(app).post("/search", json={"question": "sales"})
    assert response.status_code == 503
    assert "not indexed" in response.json()["detail"]


class MeetingModel(LengthModel):
    """Notices when two searches use the model at the same time."""

    def __init__(self) -> None:
        self.meeting = Barrier(2)
        self.met = False

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        try:
            self.meeting.wait(timeout=0.2)
            self.met = True
        except BrokenBarrierError:
            # The other search did not come, as it should be
            pass
        return super().predict(pairs, batch_size, show_progress_bar)


def test_two_searches_do_not_use_the_models_at_once(
    store: ChunkStore,
) -> None:
    store.ensure(size=2)
    store.replace("3M_2018_10K", [net_sales()], [[1.0, 1.0]])
    model = MeetingModel()
    app.state.service = SearchService(
        HybridRetriever(MockEmbedding(embed_dim=2), 3, store.client),
        Reranker(model=model, batch_size=1),
    )
    http = TestClient(app)

    with ThreadPoolExecutor(2) as threads:
        responses = list(
            threads.map(
                lambda question: http.post(
                    "/search", json={"question": question}
                ),
                ["net sales", "sales"],
            )
        )

    assert [response.status_code for response in responses] == [200, 200]
    assert not model.met
