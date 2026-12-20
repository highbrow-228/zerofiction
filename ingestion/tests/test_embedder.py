# Third-party imports
import pytest


# The embedding model comes with the embed extra, CI has no torch
pytest.importorskip("sentence_transformers")

# Local imports
from ingestion.config import settings  # noqa: E402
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


def test_no_texts_no_batches() -> None:
    assert batches_by_tokens([]) == []
