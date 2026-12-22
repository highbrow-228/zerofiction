# Standard library imports
import logging
from threading import Lock

# Third-party imports
from llama_index.core.retrievers import BaseRetriever
from qdrant_client.http.exceptions import ApiException

# Local imports
from rag_agent.api.models import Hit


logger = logging.getLogger("rag_agent.api.service")


class SearchUnavailable(RuntimeError):
    """Qdrant is down or has no index, the message says so."""


class SearchService:
    """Answers search requests with the chunks the retriever finds."""

    def __init__(self, retriever: BaseRetriever) -> None:
        self.retriever = retriever
        # FastAPI calls search from many threads
        # and the tokenizer of the embedding model is not thread-safe
        self.lock = Lock()

    def search(self, question: str) -> list[Hit]:
        """Chunks that match the question, best first."""
        try:
            with self.lock:
                found = self.retriever.retrieve(question)
        except ApiException as error:
            logger.exception("Qdrant did not answer")
            raise SearchUnavailable(
                "Qdrant is down or the reports are not indexed"
            ) from error

        return [
            Hit(score=hit.score, text=hit.node.text, **hit.node.metadata)
            for hit in found
        ]
