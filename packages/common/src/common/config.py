# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantSettings(BaseSettings):
    """The index the ingestion writes and the RAG agent searches."""

    model_config = SettingsConfigDict(
        env_prefix="QDRANT_",
        env_file=".env",
        extra="ignore",
    )

    url: str = Field(
        default="http://localhost:6333",
        description="Qdrant that holds the chunks",
    )
    collection: str = Field(
        default="chunks",
        description="Qdrant collection of all reports",
    )
    embed_model: str = Field(
        default="BAAI/bge-m3",
        description="Model of the dense vectors, for chunks and questions",
    )


qdrant_settings = QdrantSettings()
