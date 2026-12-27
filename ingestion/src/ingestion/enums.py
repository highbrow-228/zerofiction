# Standard library imports
from enum import StrEnum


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
