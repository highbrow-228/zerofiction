# Standard library imports
from enum import StrEnum
from typing import Optional

# Third-party imports
from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    """Step an ingestion API job is at, in the order they run."""

    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    DESCRIBING = "describing"
    INDEXING = "indexing"
    DONE = "done"
    FAILED = "failed"


class Job(BaseModel):
    """One PDF sent to the ingestion API, from upload to Qdrant."""

    id: str = Field(description="Job id, asked for at GET /documents/{id}")
    doc_name: str = Field(description="Report name, the PDF without .pdf")
    status: JobStatus = Field(
        default=JobStatus.QUEUED,
        description="Step the job is at",
    )
    chunks: Optional[int] = Field(
        default=None,
        description="Chunks written to Qdrant, once done",
    )
    error: Optional[str] = Field(
        default=None,
        description="Why the job failed, the traceback is in the log",
    )
