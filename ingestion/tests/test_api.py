# Standard library imports
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event, Semaphore

# Third-party imports
import pytest
from fastapi.testclient import TestClient

# Local imports
from ingestion.api import endpoints, jobs
from ingestion.api.jobs import JobQueue
from ingestion.api.models import JobStatus


class FakePipeline:
    """Goes through the steps without Docling, vLLM or Qdrant."""

    def __init__(self) -> None:
        self.pdfs: list[Path] = []

    def run(self, pdf: Path, step: Callable[[JobStatus], None]) -> int:
        for status in [
            JobStatus.PARSING,
            JobStatus.CHUNKING,
            JobStatus.DESCRIBING,
            JobStatus.INDEXING,
        ]:
            step(status)
        self.pdfs.append(pdf)
        return 3


@pytest.fixture
def client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TestClient, FakePipeline]:
    fake = FakePipeline()
    monkeypatch.setattr(jobs, "UPLOADS_DIR", tmp_path)
    monkeypatch.setattr(endpoints, "queue", JobQueue(fake))  # type: ignore[arg-type]
    return TestClient(endpoints.app), fake


def wait(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        job = client.get(f"/documents/{job_id}").json()
        if job["status"] in (JobStatus.DONE, JobStatus.FAILED):
            return job
        time.sleep(0.01)
    raise TimeoutError(job_id)


def test_pdf_goes_through_the_pipeline(
    client: tuple[TestClient, FakePipeline],
    tmp_path: Path,
) -> None:
    http, fake = client
    response = http.post(
        "/documents",
        files={
            "file": ("3M_2018_10K.pdf", b"%PDF-1.7 ...", "application/pdf")
        },
    )

    assert response.status_code == 202
    job = wait(http, response.json()["id"])
    assert job["status"] == JobStatus.DONE
    assert job["chunks"] == 3
    assert fake.pdfs == [tmp_path / "3M_2018_10K.pdf"]


def test_not_a_pdf_is_refused(client: tuple[TestClient, FakePipeline]) -> None:
    http, _ = client
    response = http.post(
        "/documents",
        files={"file": ("notes.pdf", b"hello", "application/pdf")},
    )
    assert response.status_code == 400


def test_name_cannot_leave_the_uploads_folder(
    client: tuple[TestClient, FakePipeline],
    tmp_path: Path,
) -> None:
    http, _ = client
    response = http.post(
        "/documents",
        files={
            "file": ("../../etc/my report.pdf", b"%PDF", "application/pdf")
        },
    )
    assert response.json()["doc_name"] == "my_report"
    assert (tmp_path / "my_report.pdf").exists()


def test_pdf_sent_again_replaces_the_old_one(
    client: tuple[TestClient, FakePipeline],
    tmp_path: Path,
) -> None:
    http, _ = client
    for content in (b"%PDF draft", b"%PDF final"):
        http.post(
            "/documents",
            files={"file": ("3M_2018_10K.pdf", content, "application/pdf")},
        )
    assert (tmp_path / "3M_2018_10K.pdf").read_bytes() == b"%PDF final"


def test_file_without_a_usable_name_is_refused(
    client: tuple[TestClient, FakePipeline],
) -> None:
    http, _ = client
    response = http.post(
        "/documents",
        files={"file": ("...pdf", b"%PDF", "application/pdf")},
    )
    assert response.status_code == 400


def test_unknown_job_is_404(client: tuple[TestClient, FakePipeline]) -> None:
    http, _ = client
    assert http.get("/documents/no-such-job").status_code == 404


class BrokenReportPipeline:
    """Fails on one report, indexes the others."""

    def run(self, pdf: Path, step: Callable[[JobStatus], None]) -> int:
        step(JobStatus.PARSING)
        if pdf.stem == "broken":
            raise ValueError("no pages")
        return 3


def test_failed_job_says_why_and_the_next_one_runs(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    monkeypatch.setattr(
        endpoints,
        "queue",
        JobQueue(BrokenReportPipeline()),  # type: ignore[arg-type]
    )
    broken, good = (
        http.post(
            "/documents",
            files={"file": (name, b"%PDF", "application/pdf")},
        ).json()["id"]
        for name in ("broken.pdf", "good.pdf")
    )

    job = wait(http, broken)
    assert job["status"] == "failed"
    assert "no pages" in job["error"]
    assert wait(http, good)["status"] == "done"


class WaitingPipeline:
    """Stops at the describing step until it is released."""

    def __init__(self) -> None:
        self.started = Semaphore(0)
        self.release = Event()

    def run(self, pdf: Path, step: Callable[[JobStatus], None]) -> int:
        step(JobStatus.DESCRIBING)
        self.started.release()
        self.release.wait(timeout=5)
        return 3


def test_job_shows_its_step_while_the_next_one_waits(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    pipeline = WaitingPipeline()
    monkeypatch.setattr(
        endpoints,
        "queue",
        JobQueue(pipeline),  # type: ignore[arg-type]
    )
    first, second = (
        http.post(
            "/documents",
            files={"file": (name, b"%PDF", "application/pdf")},
        ).json()["id"]
        for name in ("a.pdf", "b.pdf")
    )

    assert pipeline.started.acquire(timeout=5)
    # A second worker would start the second job in this time
    assert not pipeline.started.acquire(timeout=0.2)
    assert http.get(f"/documents/{first}").json()["status"] == "describing"
    assert http.get(f"/documents/{second}").json()["status"] == "queued"

    pipeline.release.set()
    assert wait(http, second)["status"] == "done"
