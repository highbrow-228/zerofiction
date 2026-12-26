# Third-party imports
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LangfuseSettings(BaseSettings):
    """Where traces go, only the keys belong in .env."""

    model_config = SettingsConfigDict(
        env_prefix="LANGFUSE_",
        env_file=".env",
        extra="ignore",
    )

    base_url: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse that stores the traces",
    )
    public_key: str = Field(
        default="",
        description="Public key of the Langfuse project",
    )
    secret_key: str = Field(
        default="",
        description="Secret key of the Langfuse project",
    )


langfuse_settings = LangfuseSettings()
