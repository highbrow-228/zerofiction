# Standard library imports
from typing import Optional

# Third-party imports
from pydantic import BaseModel, Field

# Local imports
from evals.enums import Verdict


class Evidence(BaseModel):
    doc_name: str = Field(description="Report name, the PDF without .pdf")
    page: int = Field(description="PDF page index, counted from zero")


class GoldenQuestion(BaseModel):
    """One line of dev.jsonl or test.jsonl."""

    id: str = Field(description="FinanceBench id, or trap_NN for a trap")
    question_type: str = Field(
        description="FinanceBench type, or the reason why a trap has no answer",
    )
    question: str = Field(description="Question text, as the user asks it")
    answer: Optional[str] = Field(description="Gold answer, None for a trap")
    evidence: list[Evidence] = Field(
        description="Pages with the answer, empty for a trap",
    )


class Judgement(BaseModel):
    """What the judge returns about one answer."""

    # The reason goes first, so the model compares before it decides
    reason: str = Field(description="What agrees or differs, with numbers")
    verdict: Verdict = Field(description="correct or incorrect")
