# Third-party imports
import uvicorn

# Local imports
from api.config import settings


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
    )
