# Standard library imports
import asyncio
import logging
from itertools import groupby
from pathlib import Path

# Local imports
from common.logs import setup_logging
from common.progress import Progress
from ingestion.chunking.reader import MarkdownReader
from ingestion.config import CHUNKS_DIR, CONTEXT_DIR, PARSED_DIR, settings
from ingestion.contextual.describer import Describer, report_header
from ingestion.enums import ReportStatus
from ingestion.models import Chunk, ContextChunk


logger = logging.getLogger("ingestion.contextualize")


class ReportContextualizer:
    """Turns every data/chunks/<doc>.jsonl into data/context/<doc>.jsonl.

    For every report it
    1. asks the LLM for the report metadata from its first pages
    2. asks the LLM for a context line of every chunk, with its page
    3. writes the chunks with the metadata, context and text to embed

    Needs vLLM running, all reports share its request slots
    A report already in data/context with the same chunks is skipped
    so a stopped run goes on where it was
    a report chunked differently since is described again
    A report that fails is logged with its traceback and skipped
    the run then ends with exit code 1
    """

    def __init__(self) -> None:
        self.describer = Describer()

    def run(self) -> None:
        asyncio.run(self.describe_all())

    async def describe_all(self) -> None:
        CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
        reports = sorted(CHUNKS_DIR.glob("*.jsonl"))
        todo: list[Path] = []
        for path in reports:
            out = CONTEXT_DIR / path.name
            # str.splitlines would also cut at U+2028 inside a text
            done = out.read_bytes() if out.exists() else b""
            chunks = path.read_bytes()
            # Read as Chunk, so only the chunk fields are compared
            if [
                Chunk.model_validate_json(line) for line in done.splitlines()
            ] != [
                Chunk.model_validate_json(line) for line in chunks.splitlines()
            ]:
                todo.append(path)
        logger.info(
            f"Describing {len(todo)} reports into {CONTEXT_DIR},"
            f" {len(reports) - len(todo)} were done before"
        )
        progress = Progress(len(todo))
        failed: list[str] = []

        async def describe(path: Path) -> None:
            try:
                header, chunks = await self.describe(path)
            except Exception:
                logger.exception(
                    f"{path.stem}: {ReportStatus.FAILED}, going on"
                )
                failed.append(path.stem)
                logger.info(
                    f"{progress.step()} {path.stem} {ReportStatus.FAILED}"
                )
                return
            logger.info(
                f"{progress.step()} {path.stem} {ReportStatus.DONE}:"
                f" {len(chunks)} chunks, {header}"
            )

        # All reports start at once
        await asyncio.gather(*(describe(path) for path in todo))

        logger.info(f"Described {len(todo)} reports in {progress.elapsed()}")
        if failed:
            logger.error(f"{len(failed)} reports failed: {', '.join(failed)}")
            raise SystemExit(1)

    async def describe(self, path: Path) -> tuple[str, list[ContextChunk]]:
        lines = path.read_bytes().splitlines()
        chunks = [Chunk.model_validate_json(line) for line in lines]
        out = CONTEXT_DIR / path.name

        # Parsing that lost every page leaves an empty report
        if not chunks:
            logger.warning(f"{path.stem}: no chunks, so nothing to describe")
            out.write_text("", encoding="utf-8")
            return "", []

        markdown = (PARSED_DIR / f"{path.stem}.md").read_text(encoding="utf-8")
        blocks = MarkdownReader(markdown).read()
        pages = {
            page: "\n\n".join(block.text for block in group)
            for page, group in groupby(blocks, key=lambda block: block.page)
        }
        first = "\n\n".join(
            text for page, text in pages.items() if page < settings.meta_pages
        )

        meta = await self.describer.metadata(first)
        header = report_header(meta)
        contexts = await asyncio.gather(
            *(
                self.describer.context(header, pages[chunk.page], chunk.text)
                for chunk in chunks
            )
        )

        described = [
            ContextChunk(
                **chunk.model_dump(),
                **meta.model_dump(),
                context=context,
                embed_text=f"{header}\n\n{context}\n\n{chunk.text}",
            )
            for chunk, context in zip(chunks, contexts, strict=True)
        ]

        # A run stopped while writing must not leave a file that looks done
        text = "".join(chunk.model_dump_json() + "\n" for chunk in described)
        partial = out.with_suffix(".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(out)
        logger.debug(f"{path.stem}: wrote {out}")
        return header, described


if __name__ == "__main__":
    setup_logging("ingestion")

    # The OpenAI client logs every request at INFO
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    ReportContextualizer().run()
