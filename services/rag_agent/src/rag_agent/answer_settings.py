# Standard library imports
from typing import Optional

# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AnswerSettings(BaseSettings):
    """How the RAG agent asks the model that answers."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_LLM_",
        env_file=".env",
        extra="ignore",
    )

    url: str = Field(
        default="http://localhost:4000/v1",
        description="LiteLLM that sends the questions to the model",
    )
    model: str = Field(
        default="claude-sonnet",
        description="Model that answers, a name in infra/litellm/config.yaml",
    )
    max_tokens: int = Field(
        default=8000,
        # Sonnet writes about 85 to 130 tokens a second
        # so more would not fit the 120s. timeout of the LLM client
        description="Most tokens of an answer, the thinking of Claude counts",
    )
    temperature: Optional[float] = Field(
        default=None,
        description="None is not sent, new Claude models refuse any value",
    )


answer_settings = AnswerSettings()
