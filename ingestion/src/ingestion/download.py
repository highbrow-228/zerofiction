# Standard library imports
import json
import logging
from pathlib import Path
from urllib.request import urlopen


logger = logging.getLogger("ingestion.download")

# Pinned commit, so everyone gets the same questions and PDFs ;)
COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
BASE_URL = (
    f"https://raw.githubusercontent.com/patronus-ai/financebench/{COMMIT}"
)
# Relative to the repo root
DATA_DIR = Path("data/financebench")


def fetch(url: str, path: Path) -> None:
    """Downloads a file unless it is already on disk."""
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with urlopen(url, timeout=60) as response:
        content = response.read()

    # Rename comes last
    # so an interrupted run never leaves a broken file behind
    part = path.with_name(path.name + ".part")
    part.write_bytes(content)
    part.rename(path)


def download() -> int:
    """Gets the FinanceBench questions and their PDFs, returns the PDFs."""
    questions = DATA_DIR / "financebench_open_source.jsonl"
    fetch(url=f"{BASE_URL}/data/{questions.name}", path=questions)

    # Only the reports that the open questions refer to
    with questions.open(encoding="utf-8") as lines:
        docs = sorted({json.loads(line)["doc_name"] for line in lines})

    for number, doc in enumerate(docs, start=1):
        logger.info(f"[{number}/{len(docs)}] {doc}")
        fetch(f"{BASE_URL}/pdfs/{doc}.pdf", DATA_DIR / "pdfs" / f"{doc}.pdf")

    return len(docs)
