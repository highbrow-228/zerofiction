# Third-party imports
from fastapi import FastAPI, HTTPException, Request

# Local imports
from rag_agent.api.models import Hit, SearchRequest
from rag_agent.api.service import SearchUnavailable


# __main__ puts a SearchService into app.state.service
app = FastAPI(title="zerofiction RAG agent")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search")
def search(body: SearchRequest, request: Request) -> list[Hit]:
    """Finds the chunks of all reports that match the question."""
    try:
        return request.app.state.service.search(body.question)
    except SearchUnavailable as error:
        raise HTTPException(503, str(error)) from error
