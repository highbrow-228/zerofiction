# Standard library imports
from typing import Any

# Third-party imports
import numpy as np
import pytest


# The embedding model comes with the embed extra, CI has no torch
pytest.importorskip("sentence_transformers")

# Local imports
from ingestion.config import settings  # noqa: E402
from ingestion.indexing import embedder  # noqa: E402
from ingestion.indexing.embedder import batches_by_tokens  # noqa: E402


def test_batch_size_follows_the_longest_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "embed_batch_tokens", 1000)
    lengths = [100, 500, 100, 500, 100, 100]

    batches = batches_by_tokens(lengths)

    # Two long texts fill the budget, the short ones go ten at a time
    assert batches == [[1, 3], [0, 2, 4, 5]]


def test_text_longer_than_the_budget_goes_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "embed_batch_tokens", 1000)
    assert batches_by_tokens([5000, 10]) == [[0], [1]]


class LengthModel:
    """Stands in for bge-m3, the vector of a text is its length."""

    def __init__(self, name: str, **options: Any) -> None:
        self.max_seq_length = 0

    def tokenizer(self, texts: list[str], **options: Any) -> dict[str, list]:
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts: list[str], **options: Any) -> np.ndarray:
        return np.array([[float(len(text))] for text in texts])


def test_vectors_come_in_the_order_of_the_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedder, "SentenceTransformer", LengthModel)
    # Batches go from the longest text, two batches here
    monkeypatch.setattr(settings, "embed_batch_tokens", 4)

    vectors = embedder.Embedder().embed(["a", "a b c", "a b"])

    assert vectors == [[1.0], [5.0], [3.0]]
