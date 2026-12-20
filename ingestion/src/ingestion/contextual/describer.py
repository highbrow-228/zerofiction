# Standard library imports
from typing import Optional

# Local imports
from ingestion.config import settings
from ingestion.contextual.prompts import (
    CONTEXT_SYSTEM,
    CONTEXT_USER,
    META_SYSTEM,
)
from ingestion.models import DocMeta
from llm.client import LLMClient
from llm.tokens import truncate_to_tokens


class Describer:
    """Asks the LLM about a report and its chunks.

    Holds the prompts and reads the answers
    LLMClient sends the requests and limits how many run at once
    so one Describer can be shared by all the reports of a run
    """

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    async def metadata(self, first_pages: str) -> DocMeta:
        return await self.llm.structured(
            META_SYSTEM,
            truncate_to_tokens(first_pages, settings.page_tokens),
            DocMeta,
            max_tokens=120,
        )

    async def context(self, header: str, page: str, fragment: str) -> str:
        # A whole page and a huge table do not fit the model together
        prompt = CONTEXT_USER.format(
            report=header,
            page=truncate_to_tokens(page, settings.page_tokens),
            fragment=truncate_to_tokens(fragment, settings.fragment_tokens),
        )
        answer = await self.llm.complete(CONTEXT_SYSTEM, prompt, max_tokens=60)
        return answer.strip().split("\n")[0]


def report_header(meta: DocMeta) -> str:
    """Writes the metadata as "3M 10-K annual report, fiscal year 2018"."""
    period = ""

    if meta.fiscal_year:
        period = f"fiscal year {meta.fiscal_year}"

    if meta.fiscal_year and meta.quarter:
        period = f"fiscal {meta.fiscal_year} Q{meta.quarter}"

    title = f"{meta.organization} {meta.document_type}"

    return f"{title}, {period}" if period else title
