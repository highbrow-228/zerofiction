# Standard library imports
from typing import Optional

# Third-party imports
from pydantic import BaseModel, Field

# Local imports
from common.models import Claim


class SearchRequest(BaseModel):
    """What another service asks the RAG agent to find."""

    question: str = Field(
        min_length=2,
        max_length=2000,
        description="Question about the reports, in plain English",
        # Swagger fills the field with it, a request still needs a question
        examples=["What was the net revenue of 3M in 2018?"],
    )


class Hit(BaseModel):
    """One chunk of a report found for a question."""

    score: float = Field(
        description="Reranker score from 0 to 1, higher is better"
    )
    doc_name: str = Field(description="Report name, the PDF without .pdf")
    page: int = Field(description="PDF page index, counted from zero")
    section: Optional[str] = Field(description="Nearest heading above")
    kind: str = Field(description="text or table")
    organization: str = Field(description="Short name of the issuer")
    document_type: str = Field(description="For example 10-K annual report")
    fiscal_year: Optional[int] = Field(description="Fiscal year of the report")
    quarter: Optional[int] = Field(description="1 to 4, None for a full year")
    context: str = Field(
        description="LLM line on the chunk's topics, not a source to quote",
    )
    text: str = Field(description="Original text, a table is in Markdown")


class Draft(Claim):
    """What the LLM returns, an Answer has pages instead of fragments."""

    fragments: list[int] = Field(
        description="Numbers of the fragments the answer is taken from",
    )
    missing: Optional[str] = Field(
        description="What the fragments lack to answer, null if they do not",
    )
