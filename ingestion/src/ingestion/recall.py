# Standard library imports
import json
import logging
from statistics import mean
from typing import Optional

# Third-party imports
from qdrant_client import models

# Local imports
from common.config.qdrant import qdrant_settings
from ingestion.config import GOLDEN_DEV
from ingestion.enums import SearchMode
from ingestion.indexing.embedder import Embedder
from ingestion.indexing.store import ChunkStore


logger = logging.getLogger("ingestion.recall")

# Chunks fetched per question, enough for Recall@10 in pages
TOP = 100


class RecallCheck:
    """Measures how well the Qdrant collection finds the answer pages.

    For every dev question with evidence it
    1. ranks the chunks of all reports by dense, BM25 and hybrid search
    2. turns the chunks into pages, in the order they first appear
    3. scores the pages against the evidence pages

    Only search is measured: no reranker, no filters, no LLM
    """

    def __init__(self, embedder: Optional[Embedder] = None) -> None:
        # A caller that has the model loaded shares it
        self.embedder = embedder or Embedder()
        self.client = ChunkStore().client

    def run(self) -> dict[SearchMode, dict[str, float]]:
        """Mean MRR and Recall@k of every search mode."""
        lines = GOLDEN_DEV.read_text(encoding="utf-8").splitlines()
        questions = [
            question
            for question in map(json.loads, lines)
            if question["evidence"]
        ]
        vectors = self.embedder.embed([q["question"] for q in questions])
        logger.info(
            f"Checking {len(questions)} dev questions against"
            f" {qdrant_settings.collection}"
        )

        metrics: dict[SearchMode, dict[str, float]] = {}

        for mode in SearchMode:
            scores: list[dict[str, float]] = []

            for question, vector in zip(questions, vectors, strict=True):
                pages = self.pages(mode, question["question"], vector)
                evidence = {
                    (e["doc_name"], e["page"]) for e in question["evidence"]
                }
                first = next(
                    (
                        rank
                        for rank, page in enumerate(pages)
                        if page in evidence
                    ),
                    None,
                )
                score = {"MRR": 0.0 if first is None else 1 / (first + 1)}
                for k in (1, 5, 10):
                    found = evidence & set(pages[:k])
                    score[f"Recall@{k}"] = len(found) / len(evidence)
                scores.append(score)

            metrics[mode] = {
                name: round(mean(s[name] for s in scores), 3)
                for name in scores[0]
            }
            logger.info(
                f"{mode}: "
                + ", ".join(
                    f"{name} {value:.3f}"
                    for name, value in metrics[mode].items()
                )
            )

        return metrics

    def pages(
        self,
        mode: SearchMode,
        text: str,
        vector: list[float],
    ) -> list[tuple[str, int]]:
        """Pages of the top chunks, best first, each page once."""
        bm25 = models.TextQuery(text=models.TextQueryInput(query=text))

        match mode:
            case SearchMode.DENSE:
                query, using, prefetch = vector, None, None
            case SearchMode.BM25:
                query, using, prefetch = bm25, "embed_text", None
            case SearchMode.HYBRID:
                query = models.FusionQuery(fusion=models.Fusion.RRF)
                using = None
                prefetch = [
                    models.Prefetch(query=vector, limit=TOP),
                    models.Prefetch(query=bm25, using="embed_text", limit=TOP),
                ]

        points = self.client.query_points(
            qdrant_settings.collection,
            query=query,
            using=using,
            prefetch=prefetch,
            limit=TOP,
            with_payload=["doc_name", "page"],
        ).points

        pages = [
            (p.payload["doc_name"], p.payload["page"])
            for p in points
            if p.payload
        ]

        return list(dict.fromkeys(pages))
