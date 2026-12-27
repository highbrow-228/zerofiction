# Standard library imports
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated
from uuid import uuid4

# Third-party imports
from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.responses import JSONResponse

# Local imports
from common.logs import request_id
from common.models import Answer
from rag_agent.api.errors import AnswerUnavailable, SearchUnavailable
from rag_agent.api.models import Hit, SearchRequest


logger = logging.getLogger("rag_agent.api.endpoints")

# __main__ puts a SearchService into app.state.service
# and an AnswerService into app.state.answers
app = FastAPI(title="zerofiction RAG agent")

# A form, not JSON, so Swagger shows a field to type the question in
QuestionForm = Annotated[SearchRequest, Form()]


@app.middleware("http")
async def mark_request(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Gives the request an id that every log line of it carries."""
    # A caller that sends its own id finds its request in these logs
    current = request.headers.get("X-Request-ID") or uuid4().hex[:8]
    request_id.set(current)
    try:
        response = await call_next(request)
    except Exception:
        # The answer to an unexpected error keeps the id too
        # so the client can name the request that failed
        logger.exception("The request failed")
        response = JSONResponse(
            {"detail": "Internal Server Error"},
            status_code=500,
        )
    response.headers["X-Request-ID"] = current
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search")
def search(body: QuestionForm, request: Request) -> list[Hit]:
    """Finds the chunks of all reports that match the question."""
    try:
        return request.app.state.service.search(body.question)
    except SearchUnavailable as error:
        raise HTTPException(503, str(error)) from error


@app.post("/answer")
async def answer(body: QuestionForm, request: Request) -> Answer:
    """Answers the question with the pages the answer is taken from."""
    try:
        return await request.app.state.answers.answer(body.question)
    except (SearchUnavailable, AnswerUnavailable) as error:
        raise HTTPException(503, str(error)) from error
