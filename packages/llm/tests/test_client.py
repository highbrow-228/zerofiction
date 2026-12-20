# Standard library imports
import asyncio
from typing import Any

# Third-party imports
import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel

# Local imports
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


def test_each_event_loop_gets_its_own_session() -> None:
    client = LLMClient()

    async def session() -> asyncio.Semaphore:
        return client.session()[1]

    first = asyncio.run(session())
    second = asyncio.run(session())
    assert first is not second


def test_truncate_keeps_the_first_tokens() -> None:
    assert truncate_to_tokens("one two three", 2) == "one two"
    assert truncate_to_tokens("short", 100) == "short"
