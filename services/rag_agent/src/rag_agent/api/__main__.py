# Standard library imports
import logging

# Third-party imports
import uvicorn
from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Local imports
from common.config import qdrant_settings
from common.logs import setup_logging
from rag_agent.api.endpoints import app
from rag_agent.api.service import SearchService
from rag_agent.config import settings
from rag_agent.retriever import HybridRetriever


setup_logging("rag_agent")

# The Qdrant client and the Hugging Face hub log every request at INFO
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

# Loaded before the port opens, so a healthy service can search
app.state.service = SearchService(
    HybridRetriever(
        HuggingFaceEmbedding(
            qdrant_settings.embed_model,
            device=settings.embed_device,
            # LlamaIndex would download the model again into its own cache
            cache_folder=HF_HUB_CACHE,
        )
    )
)

uvicorn.run(app, host=settings.host, port=settings.port, log_config=None)
