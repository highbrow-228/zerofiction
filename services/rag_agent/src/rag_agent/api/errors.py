class SearchUnavailable(RuntimeError):
    """Qdrant is down or has no index, the message says so."""


class AnswerUnavailable(RuntimeError):
    """The LLM gave no usable answer, the message says why."""
