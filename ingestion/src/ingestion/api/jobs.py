# Standard library imports
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Optional

# Local imports
from ingestion.api.models import Job, JobStatus
from ingestion.config import UPLOADS_DIR


if TYPE_CHECKING:
    # Local imports
    from ingestion.api.pipeline import DocumentPipeline


logger = logging.getLogger("ingestion.api.jobs")


class InvalidUpload(ValueError):
    """The uploaded file cannot be indexed, the message says why."""


class JobQueue:
    """Runs uploaded PDFs through DocumentPipeline, one at a time.

    One GPU, so one document at a time, the others wait in the queue
    shortcut: jobs live in memory and are lost on restart
    planned: Procrastinate on the Postgres of docker-compose.yml
    with a separate worker that holds the GPU models
    """

    def __init__(self, pipeline: Optional["DocumentPipeline"] = None) -> None:
        # Docling and the embedding model load on the first job
        self.pipeline = pipeline
        self.jobs: dict[str, Job] = {}
        self.worker = ThreadPoolExecutor(max_workers=1)

    def submit(self, filename: Optional[str], content: bytes) -> Job:
        """Saves the PDF and queues it, a PDF sent again replaces the old."""
        if not content.startswith(b"%PDF"):
            raise InvalidUpload("The file is not a PDF")

        # The name becomes a file path, so it keeps only safe characters
        name = re.sub(r"[^\w.-]", "_", Path(filename or "").stem)
        if not name.strip("._"):
            raise InvalidUpload("The file has no usable name")

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        pdf = UPLOADS_DIR / f"{name}.pdf"
        pdf.write_bytes(content)

        job = Job(id=uuid.uuid4().hex, doc_name=name)
        self.jobs[job.id] = job
        self.worker.submit(self.run, job, pdf)
        logger.info(f"{name}: queued as job {job.id}")
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def run(self, job: Job, pdf: Path) -> None:
        def step(status: JobStatus) -> None:
            job.status = status
            logger.info(f"{job.doc_name}: {status}")

        try:
            if self.pipeline is None:
                # Imported here: Docling and torch take seconds to load
                # and the tests run without them
                # Local imports
                from ingestion.api.pipeline import DocumentPipeline

                self.pipeline = DocumentPipeline()
            job.chunks = self.pipeline.run(pdf, step)
        except Exception as error:
            logger.exception(f"{job.doc_name}: failed")
            job.status = JobStatus.FAILED
            job.error = repr(error)
            return

        job.status = JobStatus.DONE
        logger.info(f"{job.doc_name}: done, {job.chunks} chunks in Qdrant")
