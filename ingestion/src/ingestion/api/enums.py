# Standard library imports
from enum import StrEnum


class JobKind(StrEnum):
    """What an ingestion API job does."""

    DOCUMENT = "document"
    DOWNLOAD = "download"
    INDEX = "index"
    RECALL = "recall"


class JobStatus(StrEnum):
    """Step an ingestion API job is at, a job goes through some of them."""

    QUEUED = "queued"
    DOWNLOADING = "downloading"
    PARSING = "parsing"
    CHUNKING = "chunking"
    DESCRIBING = "describing"
    INDEXING = "indexing"
    MEASURING = "measuring"
    DONE = "done"
    FAILED = "failed"
