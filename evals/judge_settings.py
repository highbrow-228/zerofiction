# Standard library imports
from typing import Optional

# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class JudgeSettings(BaseSettings):
    """How the judge asks its model."""

    model_config = SettingsConfigDict(
        env_prefix="JUDGE_",
        env_file=".env",
        extra="ignore",
    )

    url: str = Field(
        default="http://localhost:4000/v1",
        description="LiteLLM that sends the answers to the judge model",
    )
    model: str = Field(
        default="gpt",
        description="Model that judges, a name in infra/litellm/config.yaml",
    )
    max_tokens: int = Field(
        default=1000,
        description="Most tokens of a judgement, the reason and the verdict",
    )
    temperature: Optional[float] = Field(
        default=0.0,
        description="None is not sent, for a model that refuses any value",
    )


judge_settings = JudgeSettings()
