# Standard library imports
import logging

# Third-party imports
import uvicorn

# Local imports
from common.logs import setup_logging
from ingestion.api.endpoints import app
from ingestion.config import settings


setup_logging("ingestion")

# The OpenAI client logs every request at INFO
logging.getLogger("httpx2").setLevel(logging.WARNING)

uvicorn.run(
    app, 
    host=settings.host, 
    port=settings.port, 
    log_config=None
)
