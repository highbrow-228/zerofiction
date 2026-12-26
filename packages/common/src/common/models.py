# Standard library imports
from typing import Optional

# Third-party imports
from pydantic import BaseModel, Field


class Source(BaseModel):
    """A page that backs an answer."""

    doc_name: str = Field(description="Report name, the PDF without .pdf")
    page: int = Field(description="PDF page index, counted from zero")


class Claim(BaseModel):
    """What is said about a question, without what backs it."""

    # The text goes first, so a model writes the calculation before the value
    text: str = Field(description="Answer in one to four sentences")
    value: Optional[float] = Field(
        description="Main number of the answer, null if it is not a number",
    )
    unit: Optional[str] = Field(
        description='Unit of value, for example "USD millions", "%", "ratio"',
    )
    period: Optional[str] = Field(
        description='Period of the answer, for example "FY2022", "Q2 2023"',
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="How well the reports support the answer, 0 to 1",
    )


class Answer(Claim):
    """An answer to a question about the reports.

    No sources means the reports do not answer the question
    """

    sources: list[Source] = Field(
        description="Pages that back the answer, the most important first",
    )
