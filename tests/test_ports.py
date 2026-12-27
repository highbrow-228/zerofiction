# Standard library imports
import re
from pathlib import Path

# Third-party imports
import pytest

# Local imports
from api.config import Settings as APISettings
from common.config.qdrant import QdrantSettings
from ingestion.config import Settings as IngestionSettings
from llm.config import LLMSettings
from rag_agent.answer_settings import AnswerSettings
from rag_agent.config import Settings as RAGSettings


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("name", "default"),
    [
        ("API_PORT", APISettings.model_fields["port"].default),
        ("INGESTION_PORT", IngestionSettings.model_fields["port"].default),
        ("RAG_PORT", RAGSettings.model_fields["port"].default),
        ("QDRANT_PORT", QdrantSettings.model_fields["url"].default),
        ("VLLM_PORT", LLMSettings.model_fields["base_url"].default),
        ("LITELLM_PORT", AnswerSettings.model_fields["url"].default),
    ],
)
def test_compose_and_settings_have_the_same_port(
    name: str, default: object
) -> None:
    # Compose cannot read the settings, so it repeats the ports
    files = [*ROOT.glob("docker-compose*.yml"), *ROOT.glob("infra/*/*.yml")]
    text = "".join(file.read_text() for file in files)
    [port] = set(re.findall(rf"{name}:-(\d+)", text))
    assert port in re.findall(r"\d+", str(default))
