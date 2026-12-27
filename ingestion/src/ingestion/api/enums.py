# Standard library imports
from enum import StrEnum


class JobStatus(StrEnum):
    """Step an ingestion API job is at, in the order they run."""

    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    DESCRIBING = "describing"
    INDEXING = "indexing"
    DONE = "done"
    FAILED = "failed"
