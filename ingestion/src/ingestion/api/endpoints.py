# Third-party imports
from fastapi import FastAPI, HTTPException, UploadFile

# Local imports
from ingestion.api.enums import JobKind
from ingestion.api.jobs import JobQueue
from ingestion.api.models import Job
from ingestion.errors import InvalidUpload


app = FastAPI(title="zerofiction ingestion")
queue = JobQueue()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", status_code=202)
async def upload(file: UploadFile) -> Job:
    """Queues a PDF to be parsed, chunked, described and indexed.

    A PDF with the name of one sent before replaces it in Qdrant
    """
    try:
        return queue.submit(file.filename, await file.read())
    except InvalidUpload as error:
        raise HTTPException(400, str(error)) from error


@app.post("/corpus/download", status_code=202)
def download_corpus() -> Job:
    """Queues the download of the FinanceBench questions and PDFs.

    Files already in data/financebench are skipped
    """
    return queue.start(JobKind.DOWNLOAD)


@app.post("/corpus/index", status_code=202)
def index_corpus() -> Job:
    """Queues parse, chunk, describe and index of every downloaded PDF.

    About 3 hours from scratch on one GPU
    each step skips what it finished before
    """
    return queue.start(JobKind.INDEX)


@app.post("/recall", status_code=202)
def measure_recall() -> Job:
    """Queues a check of how often search finds the dev answer pages."""
    return queue.start(JobKind.RECALL)


@app.get("/jobs")
def jobs() -> list[Job]:
    """Every job since the service started, the oldest first."""
    return list(queue.jobs.values())


@app.get("/jobs/{job_id}")
@app.get("/documents/{job_id}")
def status(job_id: str) -> Job:
    job = queue.jobs.get(job_id)

    if job is None:
        raise HTTPException(404, "No such job")

    return job
