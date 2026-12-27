# Standard library imports
import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

# Local imports
from ingestion.api.enums import JobStatus
from ingestion.chunk import ReportChunker
from ingestion.config import CHUNKS_DIR, CONTEXT_DIR, PARSED_DIR
from ingestion.contextualize import ReportContextualizer
from ingestion.enums import SearchMode
from ingestion.index import ReportIndexer
from ingestion.parse import ReportParser
from ingestion.recall import RecallCheck


logger = logging.getLogger("ingestion.api.pipeline")


class DocumentPipeline:
    """Runs one PDF or the whole corpus through the steps of indexing.

    parse, chunk, describe and index, each writes its files in data/
    the last one writes to Qdrant
    Loads Docling and the embedding model once, on the GPU
    """

    def __init__(self) -> None:
        self.parser = ReportParser()
        self.chunker = ReportChunker()
        self.indexer = ReportIndexer()
        self.contextualizer = ReportContextualizer()
        for folder in (PARSED_DIR, CHUNKS_DIR, CONTEXT_DIR):
            folder.mkdir(parents=True, exist_ok=True)

    def run(self, pdf: Path, step: Callable[[JobStatus], None]) -> int:
        """Indexes the PDF and returns how many chunks it has.

        step gets the JobStatus of each step as it starts
        """
        name = pdf.stem

        step(JobStatus.PARSING)
        # A PDF sent again is parsed again, not loaded from before
        (PARSED_DIR / f"{name}.json").unlink(missing_ok=True)
        self.parser.write_markdown(pdf)

        step(JobStatus.CHUNKING)
        self.chunker.chunk(PARSED_DIR / f"{name}.md")

        step(JobStatus.DESCRIBING)
        asyncio.run(self.contextualizer.describe(CHUNKS_DIR / f"{name}.jsonl"))

        step(JobStatus.INDEXING)
        return self.indexer.index(CONTEXT_DIR / f"{name}.jsonl")

    def index_corpus(self, step: Callable[[JobStatus], None]) -> int:
        """Indexes every PDF of data/financebench/pdfs, returns the chunks.

        Each step skips the reports it finished before
        so a stopped run goes on where it was
        """
        step(JobStatus.PARSING)
        self.parser.run()

        step(JobStatus.CHUNKING)
        self.chunker.run()

        step(JobStatus.DESCRIBING)
        self.contextualizer.run()

        step(JobStatus.INDEXING)
        return self.indexer.run()

    def recall(self) -> dict[SearchMode, dict[str, float]]:
        # The embedding model of the indexer is already on the GPU
        return RecallCheck(self.indexer.embedder).run()
