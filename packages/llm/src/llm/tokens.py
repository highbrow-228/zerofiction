# Standard library imports
from functools import cache

# Third-party imports
import tiktoken

# Local imports
from llm.config import settings


@cache
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(settings.tokenizer)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Keeps only the first max_tokens tokens of text.

    A model's context window is counted in tokens, not characters
    so a long page or table is cut before it goes into a prompt
    and the whole prompt still fits the model

    Tokens are counted with tiktoken, close to the model's own count
    leave some room below the model's limit

    truncate_to_tokens("one two three", 2) == "one two"
    """
    tokens = encoding().encode(text, disallowed_special=())
    return encoding().decode(tokens[:max_tokens])
