# Standard library imports
import logging
import time
from threading import Lock

# Third-party imports
from llama_index.core.retrievers import BaseRetriever
from qdrant_client.http.exceptions import ApiException

# Local imports
from rag_agent.api.errors import SearchUnavailable
from rag_agent.api.models import Hit
from rag_agent.config import settings
from rag_agent.reranker import Reranker


logger = logging.getLogger("rag_agent.api.search_service")


class SearchService:
    """Answers search requests with the chunks the retriever finds, reranked."""

    def __init__(self, retriever: BaseRetriever, reranker: Reranker) -> None:
        self.retriever = retriever
        self.reranker = reranker
        # FastAPI calls search from many threads
        # and the tokenizers of the models are not thread-safe
        self.lock = Lock()

    def search(self, question: str) -> list[Hit]:
        """Chunks that match the question, best first."""
        logger.info(f"Question: {question!r}")
        started = time.perf_counter()
        try:
            with self.lock:
                found = self.reranker.postprocess_nodes(
                    self.retriever.retrieve(question),
                    query_str=question,
                )
        except ApiException as error:
            logger.exception("Qdrant did not answer")
            raise SearchUnavailable(
                "Qdrant is down or the reports are not indexed"
            ) from error

        hits = [
            Hit(score=hit.score, text=hit.node.text, **hit.node.metadata)
            for hit in found[: settings.top_k]
        ]
        # The number is the one a fragment has in the prompt of the answer
        listed = ", ".join(
            f"{number}: {hit.doc_name} p.{hit.page} {hit.kind} {hit.score:.3f}"
            for number, hit in enumerate(hits, start=1)
        )
        logger.info(
            f"Kept {len(hits)} of {len(found)} chunks"
            f" in {time.perf_counter() - started:.2f}s.: {listed}"
        )
        for hit in hits:
            logger.debug(f"{hit.doc_name} p.{hit.page}: {hit.text!r}")

        return hits
