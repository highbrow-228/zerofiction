# Standard library imports
import logging
from typing import Any, Optional

# Third-party imports
from llama_index.core.bridge.pydantic import Field
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle


logger = logging.getLogger("rag_agent.reranker")


class Reranker(BaseNodePostprocessor):
    """Sorts found chunks by how well each one answers the question.

    A cross-encoder reads the question and a chunk together
    it is slower than vector search, so it gets only the found chunks

    SentenceTransformerRerank of LlamaIndex cuts the input at 512 tokens
    on the dev questions that lowers MRR from 0.52 to 0.45
    """

    model: Any = Field(description="CrossEncoder of sentence-transformers")
    batch_size: int = Field(description="Chunks the model reads at once")

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> list[NodeWithScore]:
        if not nodes or query_bundle is None:
            return nodes

        # The text alone does not name the company or the year
        scores = self.model.predict(
            [
                (query_bundle.query_str, hit.node.metadata["embed_text"])
                for hit in nodes
            ],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        ranked = sorted(
            (
                NodeWithScore(node=hit.node, score=float(score))
                for hit, score in zip(nodes, scores, strict=True)
            ),
            key=lambda hit: -hit.score,
        )
        logger.info(
            f"Reranked {len(ranked)} chunks,"
            f" scores from {ranked[0].score:.3f} to {ranked[-1].score:.3f}"
        )

        return ranked
