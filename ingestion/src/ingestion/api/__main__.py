# Standard library imports
import logging

# Third-party imports
import uvicorn

# Local imports
from common.logs import setup_logging
from ingestion.api.endpoints import app


setup_logging("ingestion")

# The OpenAI client logs every request at INFO
logging.getLogger("httpx2").setLevel(logging.WARNING)

uvicorn.run(
    app, 
    host="0.0.0.0", 
    port=8000, 
    log_config=None
)
