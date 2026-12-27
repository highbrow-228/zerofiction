# Standard library imports
import json
import logging
import re
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from threading import Barrier, BrokenBarrierError
from types import SimpleNamespace
from typing import Any, Optional

# Third-party imports
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException
from llama_index.core.embeddings import MockEmbedding
from openai import APIConnectionError, AuthenticationError, BadRequestError
from qdrant_client import QdrantClient

# Local imports
from common.logs import setup_logging
from ingestion.enums import BlockKind
from ingestion.indexing.store import ChunkStore
from ingestion.models import ContextChunk
from llm import client as client_module
from llm.client import LLMClient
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

    response = http.post("/search", data={"question": "net sales"})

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

    [hit] = http.post("/search", data={"question": "revenue"}).json()
    assert hit["page"] == 1


@pytest.mark.parametrize("path", ["/search", "/answer"])
def test_empty_question_is_refused(http: TestClient, path: str) -> None:
    assert http.post(path, data={"question": ""}).status_code == 422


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
    response = TestClient(app).post(path, data={"question": "sales"})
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
    response = TestClient(app).post("/search", data={"question": "sales"})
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
                    "/search", data={"question": question}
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
    response = http.post("/answer", data={"question": "net sales"})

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

    response = http.post("/answer", data={"question": "net sales"})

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

    http.post("/answer", data={"question": "How much did 3M sell?"})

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

    response = http.post("/answer", data={"question": "net sales"})

    assert response.status_code == 503
    assert "LLM" in response.json()["detail"]


class ClaudeAPI:
    """Stands in for AsyncOpenAI, refuses temperature as new Claude does."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request: Any) -> SimpleNamespace:
        if "temperature" in request:
            raise BadRequestError(
                "claude-sonnet-5-5 does not support temperature=0.0",
                response=httpx.Response(400, request=REQUEST),
                body=None,
            )
        message = SimpleNamespace(content=draft([1]))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_model_that_refuses_temperature_answers(
    http: TestClient,
    store: ChunkStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = ClaudeAPI()
    monkeypatch.setattr(client_module, "AsyncOpenAI", lambda **options: api)
    store.ensure(size=2)
    store.replace("3M_2018_10K", [net_sales()], [[1.0, 1.0]])
    app.state.answers = AnswerService(app.state.service, LLMClient())

    response = http.post("/answer", data={"question": "net sales"})

    assert response.status_code == 200
    assert response.json()["value"] == 32765


@pytest.fixture
def log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """The log file the service writes, set up as in __main__."""
    root = logging.getLogger()
    service = logging.getLogger("rag_agent")
    levels = root.level, service.level
    monkeypatch.chdir(tmp_path)
    # setup_logging replaces the hook, monkeypatch puts it back
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    with monkeypatch.context() as patch:
        # The handlers of pytest would turn basicConfig off
        patch.setattr(root, "handlers", [])
        # pytest closes its own stderr before the test runs
        patch.setattr(sys, "stderr", StringIO())
        setup_logging("rag_agent")
        added = root.handlers
    for handler in added:
        root.addHandler(handler)

    yield tmp_path / "logs" / "rag_agent.log"

    for handler in added:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(levels[0])
    service.setLevel(levels[1])


def lines_with(text: str, log: Path) -> list[str]:
    """INFO lines, since DEBUG has the raw draft and chunks as well."""
    return [
        line
        for line in log.read_text().splitlines()
        if " INFO " in line and text in line
    ]


@pytest.mark.parametrize("path", ["/search", "/answer"])
def test_every_log_line_of_a_request_has_the_id_the_client_sent(
    http: TestClient,
    store: ChunkStore,
    log: Path,
    path: str,
) -> None:
    store.ensure(size=2)
    store.replace("3M_2018_10K", [net_sales()], [[1.0, 1.0]])
    app.state.answers = AnswerService(
        app.state.service, FakeLLM(lambda system, user: draft([1]))
    )

    response = http.post(
        path,
        data={"question": "net sales"},
        headers={"X-Request-ID": "req-42"},
    )
    logging.getLogger("rag_agent.idle").info("after the request")

    assert response.headers["X-Request-ID"] == "req-42"
    # The client of the test logs too, outside the request
    *during, after = [
        line for line in log.read_text().splitlines() if " rag_agent." in line
    ]
    assert [line for line in during if "[req-42]" not in line] == []
    assert any("3M_2018_10K" in line for line in during)
    assert "[-]" in after


def test_requests_without_an_id_get_different_ones(
    http: TestClient,
    store: ChunkStore,
    log: Path,
) -> None:
    store.ensure(size=2)

    first = http.post("/search", data={"question": "net sales"})
    second = http.post("/search", data={"question": "capex"})

    first_id = first.headers["X-Request-ID"]
    second_id = second.headers["X-Request-ID"]
    assert first_id != second_id
    [first_line] = lines_with("'net sales'", log)
    [second_line] = lines_with("'capex'", log)
    assert f"[{first_id}]" in first_line
    assert f"[{second_id}]" in second_line


def test_unexpected_error_still_returns_the_request_id(
    store: ChunkStore,
) -> None:
    class BrokenModel(LengthModel):
        def predict(
            self,
            pairs: list[tuple[str, str]],
            batch_size: int,
            show_progress_bar: bool,
        ) -> list[float]:
            raise RuntimeError("CUDA out of memory")

    store.ensure(size=2)
    store.replace("3M_2018_10K", [net_sales()], [[1.0, 1.0]])
    app.state.service = SearchService(
        HybridRetriever(MockEmbedding(embed_dim=2), 3, store.client),
        Reranker(model=BrokenModel(), batch_size=1),
    )
    # Answers 500 as the real server does, instead of raising in the test
    http = TestClient(app, raise_server_exceptions=False)

    response = http.post(
        "/search",
        data={"question": "net sales"},
        headers={"X-Request-ID": "req-42"},
    )

    assert response.status_code == 500
    assert response.headers.get("X-Request-ID") == "req-42"


def test_log_lists_the_fragments_the_model_got(
    http: TestClient,
    store: ChunkStore,
    log: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def add(doc_name: str, page: int, kind: BlockKind, text: str) -> None:
        chunk = net_sales().model_copy(
            update={
                "doc_name": doc_name,
                "page": page,
                "kind": kind,
                "text": text,
                "embed_text": text,
            }
        )
        store.replace(doc_name, [chunk], [[1.0, 1.0]])

    store.ensure(size=2)
    # The reranker scores 1 / length: 0.1, 0.05 and 0.025
    add("3M_2016_10K", 7, BlockKind.TEXT, "c" * 40)
    add("3M_2017_10K", 0, BlockKind.TEXT, "b" * 20)
    add("3M_2018_10K", 55, BlockKind.TABLE, "a" * 10)
    monkeypatch.setattr(settings, "top_k", 2)
    llm = FakeLLM(lambda system, user: draft([1]))
    app.state.answers = AnswerService(app.state.service, llm)

    http.post("/answer", data={"question": "net sales"})

    [(_, prompt)] = llm.calls
    assert number_of("a" * 10, prompt) == 1
    assert number_of("b" * 20, prompt) == 2
    [listed] = lines_with("3M_2017_10K", log)
    assert re.search(r"\b1\W+3M_2018_10K\W+p\.55\W+table\W+0\.10", listed)
    assert re.search(r"\b2\W+3M_2017_10K\W+p\.0\W+text\W+0\.05", listed)
    # Cut by top_k, the model did not read it
    assert "3M_2016_10K" not in listed


# One chunk is found, so fragment 2 was never sent
@pytest.mark.parametrize(
    ("fragments", "missing", "cited", "reason", "other_reason"),
    [
        (
            [1],
            "The 2019 report is absent.",
            "[1]",
            "fragments lack the answer",
            "no fragment that was sent",
        ),
        (
            [2],
            None,
            "[2]",
            "no fragment that was sent",
            "fragments lack the answer",
        ),
    ],
    ids=["model lacks context", "fragment not sent"],
)
def test_log_tells_why_the_answer_was_refused(
    http: TestClient,
    store: ChunkStore,
    log: Path,
    fragments: list[int],
    missing: Optional[str],
    cited: str,
    reason: str,
    other_reason: str,
) -> None:
    store.ensure(size=2)
    store.replace("3M_2018_10K", [net_sales()], [[1.0, 1.0]])
    llm = FakeLLM(lambda system, user: draft(fragments, missing))
    app.state.answers = AnswerService(app.state.service, llm)

    http.post("/answer", data={"question": "net sales"})

    [line] = lines_with(cited, log)
    assert str(missing) in line
    assert len(lines_with(reason, log)) == 1
    assert lines_with(other_reason, log) == []
