# Standard library imports
from enum import StrEnum
from typing import Optional

# Third-party imports
from pydantic import BaseModel, Field


class BlockKind(StrEnum):
    """What a block of a report is."""

    TEXT = "text"
    TABLE = "table"


class ReportStatus(StrEnum):
    """How one report came out of a step: parse, chunk, context or index."""

    DONE = "done"
    FAILED = "failed"


class SearchMode(StrEnum):
    """How the recall check ranks the chunks for a question."""

    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


class Block(BaseModel):
    """One paragraph, heading or table of a parsed report."""

    page: int = Field(description="PDF page index, counted from zero")
    section: Optional[str] = Field(
        description="Nearest section heading above, None before the first",
    )
    kind: BlockKind = Field(description="What the block is")
    text: str = Field(description="Plain text, or the table in Markdown")


class Chunk(Block):
    """One line of data/chunks/<doc_name>.jsonl."""

    doc_name: str = Field(description="Report name, the PDF without .pdf")


class DocMeta(BaseModel):
    """What the LLM reads from the first pages of a report."""

    organization: str = Field(description="Short name of the issuer")
    document_type: str = Field(description="For example 10-K annual report")
    fiscal_year: Optional[int] = Field(
        default=None,
        description="Fiscal year of the period, as the report names it",
    )
    quarter: Optional[int] = Field(
        default=None,
        description="1 to 4 for a quarterly period, None otherwise",
    )


class ContextChunk(Chunk, DocMeta):
    """One line of data/context/<doc_name>.jsonl, ready to embed."""

    context: str = Field(description="LLM line: [Type] topics of the chunk")
    embed_text: str = Field(
        description="Report header, context and text, what gets embedded",
    )
