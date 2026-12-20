# Standard library imports
from pathlib import Path
from typing import Literal

# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Relative to the repo root
PARSED_DIR = Path("data/parsed")
CHUNKS_DIR = Path("data/chunks")
CONTEXT_DIR = Path("data/context")
UPLOADS_DIR = Path("data/uploads")
GOLDEN_DEV = Path("evals/datasets/golden_a/dev.jsonl")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INGESTION_",
        env_file=".env",
        extra="ignore",
    )

    chunk_size: int = Field(
        default=512,
        description="Most tokens in one text chunk, a table stays whole",
    )
    caption_size: int = Field(
        default=200,
        description="Most tokens of text before a table that join it",
    )
    noise_words: int = Field(
        default=2,
        description="Most words of a chunk dropped as noise, a page number",
    )
    tokenizer: str = Field(
        default="cl100k_base",
        description="tiktoken encoding that counts the tokens",
    )

    meta_pages: int = Field(
        default=3,
        description="First pages the LLM reads for the document metadata",
    )
    page_tokens: int = Field(
        default=6000,
        description="Most tokens of a page or of the first pages in a prompt",
    )
    fragment_tokens: int = Field(
        default=4000,
        description="Most tokens of a chunk in a prompt, a big table is cut",
    )

    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant the chunks are written to",
    )
    collection: str = Field(
        default="chunks",
        description="Qdrant collection of all reports",
    )
    embed_model: str = Field(
        default="BAAI/bge-m3",
        description="sentence-transformers model of the dense vectors",
    )
    embed_device: Literal["cpu", "cuda"] = Field(
        default="cuda",
        description="Where the embedding model runs",
    )
    embed_max_tokens: int = Field(
        default=8192,
        description="Model tokens of a chunk the embedding sees, bge-m3 max",
    )
    embed_batch_tokens: int = Field(
        default=16384,
        description="Padded model tokens in one batch, bounds GPU memory",
    )

    device: Literal["auto", "cpu", "cuda"] = Field(
        default="cuda",
        description="Where Docling runs its layout, table and OCR models",
    )
    num_threads: int = Field(
        default=8,
        description="CPU threads Docling uses to read the PDFs",
    )
    table_mode: Literal["accurate", "fast"] = Field(
        default="accurate",
        description="TableFormer mode, accurate is slower and better",
    )

    ocr: bool = Field(
        default=True,
        description="OCR the scanned pages and the text inside images",
    )
    ocr_full_page: bool = Field(
        default=False,
        description="OCR every page, not only where the PDF has no text",
    )
    ocr_fix_broken_text: bool = Field(
        default=True,
        description="OCR a page whose text layer has unreadable glyphs",
    )
    ocr_lang: list[str] = Field(
        default=["en"],
        description="RapidOCR languages, all reports are in English",
    )
    ocr_confidence: float = Field(
        default=0.5,
        description="RapidOCR drops text it reads with lower confidence",
    )
    ocr_scale: float = Field(
        default=3.0,
        description="Page image scale for OCR, 1.0 is 72 dpi",
    )
    ocr_model_size: Literal["tiny", "small", "medium"] = Field(
        default="small",
        description="PP-OCR model size, medium was no better on the scans",
    )
    ocr_model_dir: str = Field(
        default=".cache/rapidocr",
        description="Where RapidOCR downloads its models",
    )


settings = Settings()
