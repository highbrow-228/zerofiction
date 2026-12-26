# Third-party imports
from fastapi import FastAPI, HTTPException, Request

# Local imports
from common.models import Answer
from rag_agent.api.errors import AnswerUnavailable, SearchUnavailable
from rag_agent.api.models import Hit, SearchRequest


# __main__ puts a SearchService into app.state.service
# and an AnswerService into app.state.answers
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


@app.post("/answer")
async def answer(body: SearchRequest, request: Request) -> Answer:
    """Answers the question with the pages the answer is taken from."""
    try:
        return await request.app.state.answers.answer(body.question)
    except (SearchUnavailable, AnswerUnavailable) as error:
        raise HTTPException(503, str(error)) from error
