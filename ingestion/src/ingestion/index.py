# Standard library imports
import logging
from pathlib import Path

# Local imports
from common.config.qdrant import qdrant_settings
from common.progress import Progress
from ingestion.config import CONTEXT_DIR
from ingestion.enums import ReportStatus
from ingestion.errors import ReportsFailed
from ingestion.indexing.embedder import Embedder
from ingestion.indexing.store import ChunkStore
from ingestion.models import ContextChunk


logger = logging.getLogger("ingestion.index")


class ReportIndexer:
    """Writes every data/context/<doc>.jsonl into the Qdrant collection.

    For every report it
    1. embeds the embed_text of its chunks
    2. writes them in place of the report's old points

    Every report is written again on each run, it takes minutes
    A report that fails is logged with its traceback and skipped
    the run then raises ReportsFailed
    """

    def __init__(self) -> None:
        self.embedder = Embedder()
        self.store = ChunkStore()

        size = self.embedder.model.get_embedding_dimension()
        assert size, f"{qdrant_settings.embed_model} has no fixed vector size"
        self.store.ensure(size)

    def run(self) -> int:
        """Indexes every report and returns how many chunks were written."""
        reports = sorted(CONTEXT_DIR.glob("*.jsonl"))
        logger.info(
            f"Indexing {len(reports)} reports into"
            f" {qdrant_settings.collection} at {qdrant_settings.url}"
        )
        progress = Progress(len(reports))
        total = 0
        failed: list[str] = []

        for path in reports:
            try:
                count = self.index(path)
            except Exception:
                logger.exception(
                    f"{path.stem}: {ReportStatus.FAILED}, going on"
                )
                failed.append(path.stem)
                logger.info(
                    f"{progress.step()} {path.stem} {ReportStatus.FAILED}"
                )
                continue

            total += count
            logger.info(
                f"{progress.step()} {path.stem} {ReportStatus.DONE}:"
                f" {count} chunks"
            )

        logger.info(
            f"Indexed {len(reports)} reports, {total} chunks,"
            f" in {progress.elapsed()}"
        )
        if failed:
            raise ReportsFailed(
                f"{len(failed)} reports failed: {', '.join(failed)}"
            )

        return total

    def index(self, path: Path) -> int:
        lines = path.read_bytes().splitlines()
        chunks = [ContextChunk.model_validate_json(line) for line in lines]
        vectors = self.embedder.embed([chunk.embed_text for chunk in chunks])
        self.store.replace(path.stem, chunks, vectors)
        return len(chunks)
