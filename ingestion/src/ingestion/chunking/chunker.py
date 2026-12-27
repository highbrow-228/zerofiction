# Standard library imports
import re
from collections.abc import Iterable
from itertools import groupby

# Third-party imports
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Local imports
from ingestion.config import settings
from ingestion.enums import BlockKind
from ingestion.models import Block, Chunk


class Chunker:
    """Splits the blocks of a report into chunks.

    A chunk never crosses a page
    the texts of one page are merged up to chunk_size tokens
    a table is always one chunk, with the short text right before it
    that text is usually its caption or units
    a chunk of noise_words or fewer is dropped: a page number, a "None."
    shorter chunks are kept, joining them to a neighbour hurt retrieval
    docs/experiments has the retrieval tests behind these rules
    """

    def __init__(self) -> None:
        self.encoding = tiktoken.get_encoding(settings.tokenizer)
        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=settings.tokenizer,
            chunk_size=settings.chunk_size,
            chunk_overlap=0,
        )

    def split(self, doc_name: str, blocks: Iterable[Block]) -> list[Chunk]:
        chunks: list[Chunk] = []

        for _, page in groupby(blocks, key=lambda block: block.page):
            texts: list[Block] = []
            tables: list[Block] = []
            pending: list[Block] = []

            for block in page:
                if block.kind == BlockKind.TEXT:
                    pending.append(block)
                    continue

                caption = self.caption(pending)
                texts += pending
                pending = []
                tables.append(self.join(caption + [block], like=block))

            texts += pending
            chunks += [
                Chunk(doc_name=doc_name, **block.model_dump())
                for block in self.merge(texts) + tables
                # Runs of letters or digits, so "- 35 -" is one word
                if len(re.findall(r"[^\W_]+", block.text)) > settings.noise_words
            ]

        return chunks

    def caption(self, pending: list[Block]) -> list[Block]:
        """Takes the text right before a table off the pending blocks.

        It stops at caption_size tokens or after a heading
        """
        caption: list[Block] = []
        budget = settings.caption_size

        while pending and self.count(pending[-1].text) <= budget:
            block = pending.pop()
            caption.insert(0, block)
            budget -= self.count(block.text)
            if block.text.startswith("#"):
                break

        return caption

    def merge(self, blocks: list[Block]) -> list[Block]:
        """Packs the text blocks of a page into chunks of chunk_size.

        Packs like RecursiveCharacterTextSplitter on the joined text
        but keeps the section of the first block of each chunk
        a block too big for one chunk is split alone
        """
        chunks: list[Block] = []
        group: list[Block] = []
        size = 0
        separator = self.count("\n\n")

        for block in blocks:
            tokens = self.count(block.text)
            if tokens >= settings.chunk_size:
                if group:
                    chunks.append(self.join(group, like=group[0]))

                group, size = [], 0

                chunks += [
                    block.model_copy(update={"text": text})
                    for text in self.splitter.split_text(block.text)
                ]
                continue

            if group and size + separator + tokens > settings.chunk_size:
                chunks.append(self.join(group, like=group[0]))
                group, size = [], 0

            size += tokens + (separator if group else 0)
            group.append(block)

        if group:
            chunks.append(self.join(group, like=group[0]))

        return chunks

    def join(self, blocks: list[Block], like: Block) -> Block:
        """One block of the joined texts, page and section of like."""
        text = "\n\n".join(block.text for block in blocks)
        return like.model_copy(update={"text": text})

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text, disallowed_special=()))
