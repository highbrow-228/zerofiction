# Standard library imports
import asyncio

# Local imports
from ingestion.contextual.describer import Describer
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


def test_metadata_is_read_from_the_answer() -> None:
    fake = FakeLLM(
        lambda system, user: '{"organization": "3M",'
        ' "document_type": "10-K annual report", "fiscal_year": 2018}'
    )
    meta = asyncio.run(Describer(fake).metadata("first pages"))  # type: ignore[arg-type]
    assert meta.organization == "3M"
    assert meta.quarter is None
