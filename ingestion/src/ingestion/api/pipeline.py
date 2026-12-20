# Standard library imports
import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

# Local imports
from ingestion.api.models import JobStatus
from ingestion.chunk import ReportChunker
from ingestion.config import CHUNKS_DIR, CONTEXT_DIR, PARSED_DIR
from ingestion.contextualize import ReportContextualizer
from ingestion.index import ReportIndexer
from ingestion.parse import ReportParser


logger = logging.getLogger("ingestion.api.pipeline")


class DocumentPipeline:
    """Runs one PDF through the steps make runs for the whole corpus.

    parse, chunk, describe and index, each writes the same files
    in data/ as its make target, the last one writes to Qdrant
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
