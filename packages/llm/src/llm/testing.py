# Standard library imports
from collections.abc import Callable
from typing import Optional, TypeVar

# Third-party imports
from pydantic import BaseModel


Schema = TypeVar("Schema", bound=BaseModel)


class FakeLLM:
    """Answers like LLMClient, from a function, without a model.

    answer gets the system and user prompt and returns the text
    structured answers are that text read as JSON
    every call is kept in calls
    """

    def __init__(self, answer: Callable[[str, str], str]) -> None:
        self.answer = answer
        # Callers log the model they ask, as with LLMClient
        self.model = "fake"
        self.calls: list[tuple[str, str]] = []

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: Optional[float] = 0.0,
    ) -> str:
        self.calls.append((system, user))
        return self.answer(system, user)

    async def structured(
        self,
        system: str,
        user: str,
        schema: type[Schema],
        max_tokens: int,
        temperature: Optional[float] = 0.0,
    ) -> Schema:
        self.calls.append((system, user))
        return schema.model_validate_json(self.answer(system, user))
