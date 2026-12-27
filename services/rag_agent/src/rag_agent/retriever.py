# Standard library imports
import logging
from typing import Optional

# Third-party imports
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from qdrant_client import QdrantClient, models

# Local imports
from common.config.qdrant import qdrant_settings
from rag_agent.config import settings


logger = logging.getLogger("rag_agent.retriever")


class HybridRetriever(BaseRetriever):
    """Finds the chunks of all reports that match a question.

    Qdrant runs dense and BM25 search and fuses them by rank (RRF)
    BM25 works over the text index of embed_text, not a sparse vector
    so QdrantVectorStore of LlamaIndex does not fit this collection

    The text of a node is the original text of the chunk
    everything else the ingestion wrote is in its metadata
    """

    def __init__(
        self,
        embed_model: BaseEmbedding,
        candidates: int,
        client: Optional[QdrantClient] = None,
    ) -> None:
        super().__init__()
        self.embed_model = embed_model
        self.candidates = candidates
        self.client = client or QdrantClient(url=qdrant_settings.url)

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        question = query_bundle.query_str
        points = self.client.query_points(
            qdrant_settings.collection,
            prefetch=[
                # Dense
                models.Prefetch(
                    query=self.embed_model.get_query_embedding(question),
                    limit=settings.prefetch,
                ),
                # BM25
                models.Prefetch(
                    query=models.TextQuery(
                        text=models.TextQueryInput(query=question)
                    ),
                    using="embed_text",
                    limit=settings.prefetch,
                ),
            ],
            # With equal weights BM25 pulls good dense hits down
            query=models.RrfQuery(
                rrf=models.Rrf(weights=[settings.dense_weight, 1.0])
            ),
            limit=2 * settings.prefetch,
            with_payload=True,
        ).points

        # Qdrant returns equal scores in random order
        # and RRF gives many of them, so the id decides
        points.sort(key=lambda point: (-point.score, str(point.id)))
        logger.info(
            f"Qdrant fused {len(points)} chunks"
            f" from {settings.prefetch} dense and {settings.prefetch} BM25,"
            f" {min(len(points), self.candidates)} go to the reranker"
        )

        return [
            NodeWithScore(
                node=TextNode(
                    id_=str(point.id),
                    text=point.payload.pop("text"),
                    metadata=point.payload,
                    # Written by an LLM, so it is no evidence for an answer
                    # embed_text is for the reranker and has the context too
                    excluded_llm_metadata_keys=["context", "embed_text"],
                ),
                score=point.score,
            )
            for point in points[: self.candidates]
        ]
