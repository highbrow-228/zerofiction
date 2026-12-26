# Third-party imports
import torch
from sentence_transformers import SentenceTransformer

# Local imports
from common.config.qdrant import qdrant_settings
from common.device import DEVICE
from ingestion.config import settings


class Embedder:
    """Turns texts into normalized dense vectors with a local model."""

    def __init__(self) -> None:
        self.model = SentenceTransformer(
            qdrant_settings.embed_model,
            device=DEVICE,
            # float16 is 3 times faster on the GPU
            # and 3 times slower on the CPU
            model_kwargs={
                "dtype": torch.float16 if DEVICE == "cuda" else torch.float32
            },
        )
        self.model.max_seq_length = settings.embed_max_tokens

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the order of texts."""
        vectors: list[list[float]] = [[] for _ in texts]

        for batch in batches_by_tokens(self.count_tokens(texts)):
            encoded = self.model.encode(
                [texts[i] for i in batch],
                batch_size=len(batch),
                normalize_embeddings=True,
            )
            for i, vector in zip(batch, encoded, strict=True):
                vectors[i] = vector.tolist()

        return vectors

    def count_tokens(self, texts: list[str]) -> list[int]:
        """Tokens of each text as the model sees them, cut at its limit."""
        if not texts:
            return []

        ids = self.model.tokenizer(
            texts,
            truncation=True,
            max_length=settings.embed_max_tokens,
        )["input_ids"]

        return [len(text_ids) for text_ids in ids]


def batches_by_tokens(lengths: list[int]) -> list[list[int]]:
    """Groups texts into batches small enough for the GPU.

    Every text in a batch is padded to the longest one,
    so a batch needs about (number of texts) x (longest text) memory.
    The texts are sorted from longest to shortest,
    and each batch takes as many as fit in embed_batch_tokens.
    With 16384 that is two big tables of 8192 tokens,
    or 42 ordinary paragraphs of 384.

    Returns the indexes of the texts, one list per batch.
    """
    longest_first = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []

    while longest_first:
        # The first text is the longest of the batch, it sets the padding
        size = max(1, settings.embed_batch_tokens // lengths[longest_first[0]])
        batches.append(longest_first[:size])
        longest_first = longest_first[size:]

    return batches
