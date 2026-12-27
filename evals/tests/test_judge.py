# Standard library imports
import asyncio
import json
import re
from types import SimpleNamespace
from typing import Any

# Third-party imports
import pytest
from langchain_core.exceptions import OutputParserException

# Local imports
from evals.enums import Verdict
from evals.judge.judge import Judge
from evals.judge_settings import judge_settings
from llm import client as client_module
from llm.client import LLMClient


class FakeOpenAI:
    """Stands in for AsyncOpenAI, gives one verdict and keeps requests.

    options are what the client was created with, the address among them
    """

    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.options: dict[str, Any] = {}
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        content = json.dumps(
            {"reason": "32,765 against 31,657", "verdict": self.verdict}
        )
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def fake_api(monkeypatch: pytest.MonkeyPatch, verdict: str) -> FakeOpenAI:
    api = FakeOpenAI(verdict)

    def connect(**options: Any) -> FakeOpenAI:
        api.options = options
        return api

    monkeypatch.setattr(client_module, "AsyncOpenAI", connect)
    return api


@pytest.mark.parametrize(
    ("said", "verdict"),
    [("correct", Verdict.CORRECT), ("incorrect", Verdict.INCORRECT)],
)
def test_verdict_of_the_model_comes_back_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
    said: str,
    verdict: Verdict,
) -> None:
    fake_api(monkeypatch, said)

    judgement = asyncio.run(Judge(LLMClient()).correctness("q", "r", "a"))

    # A plain string is equal to the member, but is not the member
    assert judgement.verdict is verdict
    assert judgement.reason == "32,765 against 31,657"


def test_unknown_verdict_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_api(monkeypatch, "partially correct")
    judge = Judge(LLMClient())

    with pytest.raises(OutputParserException):
        asyncio.run(judge.correctness("q", "r", "a"))


def test_each_text_reaches_the_model_in_its_own_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = fake_api(monkeypatch, "incorrect")

    asyncio.run(
        Judge(LLMClient()).correctness(
            question="What were 3M net sales in FY2018?",
            reference="$32,765 million",
            answer="$31,657 million",
        )
    )

    [request] = api.requests
    [user] = [m["content"] for m in request["messages"] if m["role"] == "user"]
    tags = re.findall(r"<(\w+)>\s*(.*?)\s*</\1>", user, re.DOTALL)
    assert sorted(tags) == [
        ("answer", "$31,657 million"),
        ("question", "What were 3M net sales in FY2018?"),
        ("reference", "$32,765 million"),
    ]


def test_judge_asks_with_temperature_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = fake_api(monkeypatch, "correct")

    asyncio.run(Judge(LLMClient()).correctness("q", "r", "a"))

    [request] = api.requests
    assert request["temperature"] == 0.0


def test_judge_without_a_client_asks_the_model_of_its_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = fake_api(monkeypatch, "correct")
    monkeypatch.setattr(judge_settings, "model", "judge-model")
    monkeypatch.setattr(judge_settings, "url", "http://judge.test/v1")

    asyncio.run(Judge().correctness("q", "r", "a"))

    # Without these it is the local model that gets the question
    [request] = api.requests
    assert request["model"] == "judge-model"
    assert api.options["base_url"] == "http://judge.test/v1"


def test_judge_asks_through_the_client_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = fake_api(monkeypatch, "correct")
    llm = LLMClient(model="given-model", base_url="http://given.test/v1")

    asyncio.run(Judge(llm).correctness("q", "r", "a"))

    [request] = api.requests
    assert request["model"] == "given-model"
    assert api.options["base_url"] == "http://given.test/v1"


def test_changed_settings_change_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = fake_api(monkeypatch, "correct")
    monkeypatch.setattr(judge_settings, "max_tokens", 321)
    monkeypatch.setattr(judge_settings, "temperature", 0.7)

    asyncio.run(Judge().correctness("q", "r", "a"))

    [request] = api.requests
    assert request["max_tokens"] == 321
    assert request["temperature"] == pytest.approx(0.7)


def test_judge_temperature_none_is_left_out_of_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = fake_api(monkeypatch, "correct")
    monkeypatch.setattr(judge_settings, "temperature", None)

    asyncio.run(Judge().correctness("q", "r", "a"))

    # Not sent as null either
    [request] = api.requests
    assert "temperature" not in request
