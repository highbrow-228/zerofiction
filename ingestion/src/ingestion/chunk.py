# Standard library imports
import logging
from pathlib import Path

# Local imports
from common.logs import setup_logging
from common.progress import Progress
from ingestion.chunking.chunker import Chunker
from ingestion.chunking.reader import MarkdownReader
from ingestion.config import CHUNKS_DIR, PARSED_DIR
from ingestion.enums import BlockKind, ReportStatus
from ingestion.models import Chunk


logger = logging.getLogger("ingestion.chunk")


class ReportChunker:
    """Turns every data/parsed/<doc>.md into data/chunks/<doc>.jsonl.

    For every report it
    1. reads the paragraphs and tables of its Markdown
    2. splits them into chunks
    3. writes the chunks, one JSON per line

    A report that fails is logged with its traceback and skipped
    the run then ends with exit code 1
    """

    def __init__(self) -> None:
        self.chunker = Chunker()

    def run(self) -> None:
        CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
        reports = sorted(PARSED_DIR.glob("*.md"))
        logger.info(f"Chunking {len(reports)} reports into {CHUNKS_DIR}")
        progress = Progress(len(reports))
        total = 0
        failed: list[str] = []

        for path in reports:
            try:
                chunks = self.chunk(path)
            except Exception:
                logger.exception(
                    f"{path.stem}: {ReportStatus.FAILED}, going on"
                )
                failed.append(path.stem)
                logger.info(
                    f"{progress.step()} {path.stem} {ReportStatus.FAILED}"
                )
                continue

            total += len(chunks)
            tables = sum(chunk.kind == BlockKind.TABLE for chunk in chunks)
            logger.info(
                f"{progress.step()} {path.stem} {ReportStatus.DONE}:"
                f" {len(chunks)} chunks, {tables} of them tables"
            )

        logger.info(
            f"Chunked {len(reports)} reports into {total} chunks"
            f" in {progress.elapsed()}"
        )
        if failed:
            logger.error(f"{len(failed)} reports failed: {', '.join(failed)}")
            raise SystemExit(1)

    def chunk(self, path: Path) -> list[Chunk]:
        markdown = path.read_text(encoding="utf-8")
        blocks = MarkdownReader(markdown).read()
        chunks = self.chunker.split(path.stem, blocks)

        # Parsing that lost every page leaves an empty report
        if not chunks:
            logger.warning(f"{path.stem}: no text, so no chunks")

        lines = "".join(chunk.model_dump_json() + "\n" for chunk in chunks)
        jsonl = CHUNKS_DIR / f"{path.stem}.jsonl"
        jsonl.write_text(lines, encoding="utf-8")
        logger.debug(f"{path.stem}: wrote {jsonl}")
        return chunks


if __name__ == "__main__":
    setup_logging("ingestion")
    ReportChunker().run()
