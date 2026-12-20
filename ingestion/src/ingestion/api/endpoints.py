# Third-party imports
from fastapi import FastAPI, HTTPException, UploadFile

# Local imports
from ingestion.api.jobs import InvalidUpload, JobQueue
from ingestion.api.models import Job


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


@app.get("/documents/{job_id}")
def status(job_id: str) -> Job:
    job = queue.jobs.get(job_id)

    if job is None:
        raise HTTPException(404, "No such job")

    return job
