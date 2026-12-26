# Standard library imports
import json
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError
from typing import Optional

# Third-party imports
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException
from llama_index.core.embeddings import MockEmbedding
from openai import APIConnectionError, AuthenticationError
from qdrant_client import QdrantClient

# Local imports
from ingestion.indexing.store import ChunkStore
from ingestion.models import BlockKind, ContextChunk
from llm.testing import FakeLLM
from rag_agent.api.answer_service import AnswerService
from rag_agent.api.endpoints import app
from rag_agent.api.search_service import SearchService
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


def draft(fragments: list[int], missing: Optional[str] = None) -> str:
    """What the model returns when it claims a number."""
    return json.dumps(
        {
            "text": "Net sales were 32,765.",
            "value": 32765,
            "unit": "USD millions",
            "period": "FY2018",
            "confidence": 0.9,
            "fragments": fragments,
            "missing": missing,
        }
    )


def number_of(text: str, prompt: str) -> int:
    """Number of the fragment with the text, as the model reads it."""
    before = prompt[: prompt.index(text)]
    return int(re.findall(r'number="(\d+)"', before)[-1])


@pytest.fixture
def store() -> ChunkStore:
    return ChunkStore(QdrantClient(":memory:"))


@pytest.fixture
def http(store: ChunkStore) -> TestClient:
    app.state.service = SearchService(
        HybridRetriever(MockEmbedding(embed_dim=2), 30, store.client),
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


@pytest.mark.parametrize("path", ["/search", "/answer"])
def test_empty_question_is_refused(http: TestClient, path: str) -> None:
    assert http.post(path, json={"question": ""}).status_code == 422


@pytest.mark.parametrize("path", ["/search", "/answer"])
def test_qdrant_down_is_503(path: str) -> None:
    # Nothing listens on port 1
    app.state.service = SearchService(
        HybridRetriever(
            MockEmbedding(embed_dim=2),
            3,
            QdrantClient(url="http://127.0.0.1:1", check_compatibility=False),
        ),
        Reranker(model=LengthModel(), batch_size=1),
    )
    app.state.answers = AnswerService(
        app.state.service, FakeLLM(lambda system, user: draft([1]))
    )
    response = TestClient(app).post(path, json={"question": "sales"})
    assert response.status_code == 503
    assert "Qdrant" in response.json()["detail"]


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


def test_answer_has_the_pages_of_the_cited_fragments(
    http: TestClient,
    store: ChunkStore,
) -> None:
    def chunk(doc_name: str, page: int, text: str) -> ContextChunk:
        return net_sales().model_copy(
            update={
                "doc_name": doc_name,
                "page": page,
                "text": text,
                "embed_text": text,
            }
        )

    store.ensure(size=2)
    store.replace(
        "3M_2018_10K",
        [
            chunk("3M_2018_10K", 55, "Sales: 32,765"),
            chunk("3M_2018_10K", 55, "Sales by segment: 12,494"),
            chunk("3M_2018_10K", 0, "Sales on the cover of the report"),
        ],
        [[1.0, 1.0]] * 3,
    )
    # The longest text, so the last fragment of the prompt
    old = chunk("3M_2017_10K", 55, "Sales of the year before that: 31,657")
    store.replace("3M_2017_10K", [old], [[1.0, 1.0]])

    def cite(system: str, user: str) -> str:
        return draft(
            [
                number_of("Sales of the year before that: 31,657", user),
                # There is no such fragment
                99,
                number_of("Sales by segment: 12,494", user),
                number_of("Sales on the cover of the report", user),
                number_of("Sales: 32,765", user),
            ]
        )

    app.state.answers = AnswerService(app.state.service, FakeLLM(cite))
    response = http.post("/answer", json={"question": "net sales"})

    assert response.status_code == 200
    assert response.json() == {
        "text": "Net sales were 32,765.",
        "value": 32765,
        "unit": "USD millions",
        "period": "FY2018",
        "confidence": 0.9,
        "sources": [
            {"doc_name": "3M_2017_10K", "page": 55},
            {"doc_name": "3M_2018_10K", "page": 55},
            {"doc_name": "3M_2018_10K", "page": 0},
        ],
    }


# One chunk is found, so 1 is the only fragment that exists
@pytest.mark.parametrize(
    ("fragments", "missing", "said"),
    [
        ([], None, "enough context"),
        ([0], None, "enough context"),
        ([-1], None, "enough context"),
        ([2], None, "enough context"),
        # The model cites a real page and still lacks something
        ([1], "The 2019 report is absent.", "The 2019 report is absent."),
    ],
)
def test_not_enough_context_is_a_refusal_that_says_so(
    http: TestClient,
    store: ChunkStore,
    fragments: list[int],
    missing: Optional[str],
    said: str,
) -> None:
    store.ensure(size=2)
    store.replace("3M_2018_10K", [net_sales()], [[1.0, 1.0]])
    llm = FakeLLM(lambda system, user: draft(fragments, missing))
    app.state.answers = AnswerService(app.state.service, llm)

    response = http.post("/answer", json={"question": "net sales"})

    assert response.status_code == 200
    body = response.json()
    text = body.pop("text")
    assert "enough context" in text
    assert said in text
    assert "None" not in text
    # The draft claims this number
    assert "32,765" not in text
    assert body == {
        "value": None,
        "unit": None,
        "period": None,
        "confidence": 0,
        "sources": [],
    }


def test_model_reads_the_report_and_text_but_not_the_context(
    http: TestClient,
    store: ChunkStore,
) -> None:
    chunk = net_sales().model_copy(update={"context": "Sales grew by 99%"})
    store.ensure(size=2)
    store.replace("3M_2018_10K", [chunk], [[1.0, 1.0]])
    llm = FakeLLM(lambda system, user: draft([1]))
    app.state.answers = AnswerService(app.state.service, llm)

    http.post("/answer", json={"question": "How much did 3M sell?"})

    [(system, user)] = llm.calls
    assert "| Net sales | 32,765 |" in user
    assert "3M_2018_10K" in user
    assert "How much did 3M sell?" in user
    assert "Sales grew by 99%" not in system + user


REQUEST = httpx.Request("POST", "http://127.0.0.1:1")


@pytest.mark.parametrize(
    "error",
    [
        APIConnectionError(request=REQUEST),
        AuthenticationError(
            "Wrong key",
            response=httpx.Response(401, request=REQUEST),
            body=None,
        ),
        # LLMClient raises it after the second answer off the schema
        OutputParserException("Not JSON"),
    ],
    ids=["down", "refused", "off the schema"],
)
def test_no_answer_from_the_llm_is_503(
    http: TestClient,
    store: ChunkStore,
    error: Exception,
) -> None:
    def fail(system: str, user: str) -> str:
        raise error

    store.ensure(size=2)
    app.state.answers = AnswerService(app.state.service, FakeLLM(fail))

    response = http.post("/answer", json={"question": "net sales"})

    assert response.status_code == 503
    assert "LLM" in response.json()["detail"]
