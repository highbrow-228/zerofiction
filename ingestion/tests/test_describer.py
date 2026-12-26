# Standard library imports
import asyncio

# Third-party imports
import pytest

# Local imports
from ingestion.config import settings
from ingestion.contextual.describer import Describer
from ingestion.models import DocMeta
from llm.testing import FakeLLM


def test_context_sees_report_page_and_fragment() -> None:
    fake = FakeLLM(lambda system, user: "[Table] Cash flows, FY2023\nextra")
    describer = Describer(fake)  # type: ignore[arg-type]

    context = asyncio.run(
        describer.context("3M 10-K", "the whole page", "the fragment")
    )

    assert context == "[Table] Cash flows, FY2023"
    _, user = fake.calls[0]
    assert "Report: 3M 10-K" in user
    assert "<page>\nthe whole page\n</page>" in user
    assert "<fragment>\nthe fragment\n</fragment>" in user


def test_long_page_and_fragment_are_cut_to_their_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "page_tokens", 2)
    monkeypatch.setattr(settings, "fragment_tokens", 1)
    fake = FakeLLM(lambda system, user: "[Note] Debt")
    describer = Describer(fake)  # type: ignore[arg-type]

    asyncio.run(describer.context("3M 10-K", "one two three", "four five"))

    _, user = fake.calls[0]
    assert "<page>\none two\n</page>" in user
    assert "<fragment>\nfour\n</fragment>" in user


def test_metadata_is_read_from_the_start_of_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "page_tokens", 2)
    answer = """{"organization": "MGM", "document_type": "10-Q",
        "fiscal_year": 2023, "quarter": 2}"""
    fake = FakeLLM(lambda system, user: answer)
    describer = Describer(fake)  # type: ignore[arg-type]

    meta = asyncio.run(describer.metadata("one two three"))

    assert meta == DocMeta(
        organization="MGM",
        document_type="10-Q",
        fiscal_year=2023,
        quarter=2,
    )
    _, user = fake.calls[0]
    assert user == "one two"
