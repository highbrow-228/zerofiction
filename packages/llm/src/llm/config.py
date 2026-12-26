# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        extra="ignore",
    )

    base_url: str = Field(
        default="http://localhost:8011/v1",
        description="OpenAI-compatible API, the local vLLM by default",
    )
    api_key: str = Field(
        default="local",
        description="Key of the API, vLLM checks none",
    )
    model: str = Field(
        default="Qwen/Qwen3-8B-AWQ",
        description="Model asked by default, VLLM_MODEL in infra/vllm/.env",
    )
    concurrency: int = Field(
        default=64,
        description="Requests one client sends at the same time",
    )
    timeout: float = Field(
        default=120.0,
        description="Seconds one request may take",
    )
    max_retries: int = Field(
        default=3,
        description="Retries of a refused or failed connection",
    )
    tokenizer: str = Field(
        default="cl100k_base",
        description="tiktoken encoding that counts prompt budgets",
    )


settings = LLMSettings()
