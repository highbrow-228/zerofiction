# Standard library imports
from typing import Literal

# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        extra="ignore",
    )

    host: str = Field(
        default="0.0.0.0",
        description="Interface uvicorn binds to, 0.0.0.0 in Docker",
    )
    port: int = Field(
        default=8003,
        description="Port uvicorn listens on, also the published port",
    )

    embed_device: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description="Where questions are embedded, one at a time",
    )
    rerank_model: str = Field(
        default="Alibaba-NLP/gte-reranker-modernbert-base",
        description="Cross-encoder that sorts the found chunks",
    )
    rerank_candidates_gpu: int = Field(
        default=90,
        description="Chunks reranked on the GPU, more ranks no better",
    )
    rerank_candidates_cpu: int = Field(
        default=30,
        description="Chunks reranked on the CPU, 90 would take 9s.",
    )

    top_k: int = Field(
        default=30,
        description="Chunks returned for a question",
    )
    prefetch: int = Field(
        default=100,
        description="Chunks dense and BM25 search each give to the fusion",
    )
    dense_weight: float = Field(
        default=5.0,
        description="Weight of dense search in the fusion, BM25 has 1",
    )

    llm_url: str = Field(
        default="http://localhost:4000/v1",
        description="LiteLLM that sends the questions to the model",
    )
    llm_model: str = Field(
        default="gpt",
        description="Model that answers, a name in infra/litellm/config.yaml",
    )


settings = Settings()
