# Standard library imports
import logging

# Third-party imports
import torch
import uvicorn
from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from sentence_transformers import CrossEncoder

# Local imports
from common.config.qdrant import qdrant_settings
from common.device import DEVICE
from common.logs import setup_logging
from llm.client import LLMClient
from rag_agent.answer_settings import answer_settings
from rag_agent.api.answer_service import AnswerService
from rag_agent.api.endpoints import app
from rag_agent.api.search_service import SearchService
from rag_agent.config import settings
from rag_agent.reranker import Reranker
from rag_agent.retriever import HybridRetriever


setup_logging("rag_agent")

# The Qdrant client and the Hugging Face hub log every request at INFO
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

logging.getLogger("rag_agent.api").info(f"Reranker runs on {DEVICE}")

# Loaded before the port opens, so a healthy service can search
app.state.service = SearchService(
    HybridRetriever(
        HuggingFaceEmbedding(
            qdrant_settings.embed_model,
            device=settings.embed_device,
            # LlamaIndex would download the model again into its own cache
            cache_folder=HF_HUB_CACHE,
        ),
        candidates=max(
            settings.top_k,
            (
                settings.rerank_candidates_gpu
                if DEVICE == "cuda"
                else settings.rerank_candidates_cpu
            ),
        ),
    ),
    Reranker(
        model=CrossEncoder(
            settings.rerank_model,
            device=DEVICE,
            # 512 cuts big tables, 8192 ranks no better than 1024
            max_length=1024,
            model_kwargs={"dtype": torch.bfloat16},
        ),
        # Fastest on each device, padding costs more than it saves on the CPU
        batch_size=8 if DEVICE == "cuda" else 1,
    ),
)

app.state.answers = AnswerService(
    app.state.service,
    LLMClient(model=answer_settings.model, base_url=answer_settings.url),
)

uvicorn.run(app, host=settings.host, port=settings.port, log_config=None)
