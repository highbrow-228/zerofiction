# Standard library imports
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event, Semaphore

# Third-party imports
import pytest
from fastapi.testclient import TestClient

# Local imports
from ingestion.api import endpoints, jobs
from ingestion.api.enums import JobStatus
from ingestion.api.jobs import JobQueue
from ingestion.enums import SearchMode
from ingestion.errors import ReportsFailed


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

    def index_corpus(self, step: Callable[[JobStatus], None]) -> int:
        step(JobStatus.PARSING)
        return 27402

    def recall(self) -> dict[SearchMode, dict[str, float]]:
        return {SearchMode.DENSE: {"MRR": 0.351, "Recall@5": 0.47}}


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


def finished(http: TestClient, job_id: str) -> dict:
    """The job from GET /jobs/{id} once it has ended."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = http.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise TimeoutError(job_id)


def test_corpus_download_runs_without_loading_the_models(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    seen: list[str] = []

    def download() -> int:
        seen.append(http.get("/jobs").json()[0]["status"])
        return 84

    monkeypatch.setattr(jobs, "download", download)
    monkeypatch.setattr(endpoints, "queue", JobQueue())
    # Any import of the pipeline fails, and the job with it
    monkeypatch.setitem(sys.modules, "ingestion.api.pipeline", None)

    response = http.post("/corpus/download")

    assert response.status_code == 202
    assert response.json()["kind"] == "download"
    job = finished(http, response.json()["id"])
    assert (job["status"], job["error"]) == ("done", None)
    assert seen == ["downloading"]


def test_corpus_index_tells_how_many_chunks_it_wrote(
    client: tuple[TestClient, FakePipeline],
) -> None:
    http, _ = client

    response = http.post("/corpus/index")

    assert response.status_code == 202
    assert response.json()["kind"] == "index"
    job = finished(http, response.json()["id"])
    assert (job["status"], job["chunks"]) == ("done", 27402)


class MeasuringPipeline(FakePipeline):
    """Notes the status that the API shows during the check."""

    def __init__(self, http: TestClient) -> None:
        super().__init__()
        self.http = http
        self.seen: list[str] = []

    def recall(self) -> dict[SearchMode, dict[str, float]]:
        self.seen.append(self.http.get("/jobs").json()[0]["status"])
        return super().recall()


def test_recall_job_holds_the_metrics_of_the_search_modes(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    pipeline = MeasuringPipeline(http)
    monkeypatch.setattr(
        endpoints,
        "queue",
        JobQueue(pipeline),  # type: ignore[arg-type]
    )

    response = http.post("/recall")

    assert response.status_code == 202
    assert response.json()["kind"] == "recall"
    job = finished(http, response.json()["id"])
    assert job["status"] == "done"
    assert job["metrics"] == {"dense": {"MRR": 0.351, "Recall@5": 0.47}}
    assert pipeline.seen == ["measuring"]


class FailedReportsPipeline(FakePipeline):
    """Fails on two reports of the corpus, still measures recall."""

    def index_corpus(self, step: Callable[[JobStatus], None]) -> int:
        step(JobStatus.PARSING)
        raise ReportsFailed("2 reports failed: 3M_2018_10K, BESTBUY_2023_10K")


def test_failed_index_names_the_reports_and_the_next_job_runs(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    monkeypatch.setattr(
        endpoints,
        "queue",
        JobQueue(FailedReportsPipeline()),  # type: ignore[arg-type]
    )
    index = http.post("/corpus/index").json()["id"]
    recall = http.post("/recall").json()["id"]

    job = finished(http, index)

    assert job["status"] == "failed"
    assert "3M_2018_10K, BESTBUY_2023_10K" in job["error"]
    assert finished(http, recall)["status"] == "done"


def test_index_stays_queued_until_the_download_ends(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    started, release = Event(), Event()

    def download() -> int:
        started.set()
        release.wait(timeout=5)
        return 84

    monkeypatch.setattr(jobs, "download", download)
    http.post("/corpus/download")
    index = http.post("/corpus/index").json()["id"]

    assert started.wait(timeout=5)
    # A second worker would finish the index in this time
    time.sleep(0.2)
    assert http.get(f"/jobs/{index}").json()["status"] == "queued"

    release.set()
    assert finished(http, index)["status"] == "done"


def test_jobs_of_every_kind_are_listed_from_the_oldest(
    client: tuple[TestClient, FakePipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, _ = client
    monkeypatch.setattr(jobs, "download", lambda: 84)
    http.post("/recall")
    http.post(
        "/documents",
        files={"file": ("3M_2018_10K.pdf", b"%PDF", "application/pdf")},
    )
    last = http.post("/corpus/download").json()["id"]
    finished(http, last)

    listed = http.get("/jobs").json()

    assert [(job["kind"], job["doc_name"]) for job in listed] == [
        ("recall", None),
        ("document", "3M_2018_10K"),
        ("download", None),
    ]
