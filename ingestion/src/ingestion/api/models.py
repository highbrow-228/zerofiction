# Standard library imports
from typing import Optional

# Third-party imports
from pydantic import BaseModel, Field

# Local imports
from ingestion.api.enums import JobKind, JobStatus
from ingestion.enums import SearchMode


class Job(BaseModel):
    """One long task of the ingestion API, from the request to its end."""

    id: str = Field(description="Job id, asked for at GET /jobs/{id}")
    kind: JobKind = Field(description="What the job does")
    doc_name: Optional[str] = Field(
        default=None,
        description="Report name, the PDF without .pdf, only for a document",
    )
    status: JobStatus = Field(
        default=JobStatus.QUEUED,
        description="Step the job is at",
    )
    chunks: Optional[int] = Field(
        default=None,
        description="Chunks written to Qdrant by a document or index job",
    )
    metrics: Optional[dict[SearchMode, dict[str, float]]] = Field(
        default=None,
        description="MRR and Recall@k of every search mode, of a recall job",
    )
    error: Optional[str] = Field(
        default=None,
        description="Why the job failed, the traceback is in the log",
    )
