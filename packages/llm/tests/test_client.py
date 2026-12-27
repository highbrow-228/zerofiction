# Standard library imports
import asyncio
from types import SimpleNamespace
from typing import Any, Optional

# Third-party imports
import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel

# Local imports
from llm import client as client_module
from llm.client import LLMClient
from llm.tokens import truncate_to_tokens


class Answer(BaseModel):
    year: int


def scripted(client: LLMClient, answers: list[str]) -> list[dict]:
    """Makes the client answer from the list, keeps what it was sent."""
    sent: list[dict] = []

    async def complete(*args: Any, **extra: Any) -> str:
        sent.append(extra)
        return answers[len(sent) - 1]

    client.complete = complete  # type: ignore[method-assign]
    return sent


def test_structured_asks_for_the_schema_and_reads_it() -> None:
    client = LLMClient()
    sent = scripted(client, ['{"year": 2023}'])

    answer = asyncio.run(client.structured("s", "u", Answer, max_tokens=9))

    assert answer == Answer(year=2023)
    schema = sent[0]["response_format"]["json_schema"]
    assert schema["name"] == "Answer"
    assert schema["schema"]["properties"]["year"]["type"] == "integer"


def test_structured_asks_once_more_then_gives_up() -> None:
    client = LLMClient()
    scripted(client, ["not json", '{"year": 2023}'])
    answer = asyncio.run(client.structured("s", "u", Answer, max_tokens=9))
    assert answer.year == 2023

    scripted(client, ["not json", "still not"])
    with pytest.raises(OutputParserException):
        asyncio.run(client.structured("s", "u", Answer, max_tokens=9))


def test_truncate_keeps_the_first_tokens() -> None:
    assert truncate_to_tokens("one two three", 2) == "one two"
    assert truncate_to_tokens("short", 100) == "short"


class FakeOpenAI:
    """Stands in for AsyncOpenAI, keeps requests and how many overlap."""

    def __init__(self, answer: Optional[str]) -> None:
        self.answer = answer
        self.requests: list[dict] = []
        self.running = 0
        self.most_running = 0
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        # Lets every waiting request start before this one ends
        for _ in range(10):
            await asyncio.sleep(0)
        self.running -= 1
        message = SimpleNamespace(content=self.answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_complete_sends_the_prompts_and_returns_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeOpenAI("32,765")
    monkeypatch.setattr(client_module, "AsyncOpenAI", lambda **options: api)
    client = LLMClient(model="qwen")

    answer = asyncio.run(
        client.complete("Be exact", "Net sales?", max_tokens=9, seed=1)
    )

    assert answer == "32,765"
    assert api.requests == [
        {
            "model": "qwen",
            "messages": [
                {"role": "system", "content": "Be exact"},
                {"role": "user", "content": "Net sales?"},
            ],
            "max_tokens": 9,
            "temperature": 0.0,
            "seed": 1,
        }
    ]


def test_temperature_none_is_left_out_of_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeOpenAI('{"year": 2023}')
    monkeypatch.setattr(client_module, "AsyncOpenAI", lambda **options: api)
    client = LLMClient()

    asyncio.run(client.complete("s", "u", max_tokens=9, temperature=None))
    asyncio.run(
        client.structured("s", "u", Answer, max_tokens=9, temperature=None)
    )

    # Not sent as null either
    assert ["temperature" in request for request in api.requests] == [
        False,
        False,
    ]


def test_answer_without_text_is_an_empty_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeOpenAI(None)
    monkeypatch.setattr(client_module, "AsyncOpenAI", lambda **options: api)
    assert asyncio.run(LLMClient().complete("s", "u", max_tokens=9)) == ""


def test_no_more_than_concurrency_requests_run_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeOpenAI("ok")
    monkeypatch.setattr(client_module, "AsyncOpenAI", lambda **options: api)
    client = LLMClient(concurrency=2)

    async def ask_all() -> list[str]:
        return await asyncio.gather(
            *(client.complete("s", "u", max_tokens=9) for _ in range(6))
        )

    # The contextualizer calls asyncio.run once per uploaded report
    for _ in range(2):
        assert asyncio.run(ask_all()) == ["ok"] * 6
    assert api.most_running == 2
