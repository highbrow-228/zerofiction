# Standard library imports
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Optional

# Local imports
from ingestion.api.enums import JobKind, JobStatus
from ingestion.api.models import Job
from ingestion.config import UPLOADS_DIR
from ingestion.download import download
from ingestion.errors import InvalidUpload


if TYPE_CHECKING:
    # Local imports
    from ingestion.api.pipeline import DocumentPipeline


logger = logging.getLogger("ingestion.api.jobs")


class JobQueue:
    """Runs the long tasks of the API through DocumentPipeline.

    One GPU, so one job at a time, the others wait in the queue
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

        job = Job(id=uuid.uuid4().hex, kind=JobKind.DOCUMENT, doc_name=name)
        self.jobs[job.id] = job
        self.worker.submit(self.run, job, pdf)
        logger.info(f"{name}: queued as job {job.id}")
        return job

    def start(self, kind: JobKind) -> Job:
        """Queues a job over the whole corpus: download, index or recall."""
        job = Job(id=uuid.uuid4().hex, kind=kind)
        self.jobs[job.id] = job
        self.worker.submit(self.run, job, None)
        logger.info(f"{kind}: queued as job {job.id}")
        return job

    def run(self, job: Job, pdf: Optional[Path]) -> None:
        name = job.doc_name or job.kind

        def step(status: JobStatus) -> None:
            job.status = status
            logger.info(f"{name}: {status}")

        try:
            # A download needs no model
            if job.kind != JobKind.DOWNLOAD and self.pipeline is None:
                # Imported here: Docling and torch take seconds to load
                # and the tests run without them
                # Local imports
                from ingestion.api.pipeline import DocumentPipeline

                self.pipeline = DocumentPipeline()

            match job.kind:
                case JobKind.DOCUMENT:
                    job.chunks = self.pipeline.run(pdf, step)
                case JobKind.DOWNLOAD:
                    step(JobStatus.DOWNLOADING)
                    download()
                case JobKind.INDEX:
                    job.chunks = self.pipeline.index_corpus(step)
                case JobKind.RECALL:
                    step(JobStatus.MEASURING)
                    job.metrics = self.pipeline.recall()

        except Exception as error:
            logger.exception(f"{name}: failed")
            job.status = JobStatus.FAILED
            job.error = repr(error)
            return

        job.status = JobStatus.DONE
        logger.info(f"{name}: done")
