# Standard library imports
import asyncio
import logging
import time

# Third-party imports
from langchain_core.exceptions import OutputParserException
from openai import OpenAIError

# Local imports
from common.models import Answer, Source
from llm.client import LLMClient
from rag_agent.answer_settings import answer_settings
from rag_agent.api.errors import AnswerUnavailable
from rag_agent.api.models import Draft
from rag_agent.api.search_service import SearchService
from rag_agent.prompts import ANSWER_SYSTEM, ANSWER_USER, FRAGMENT


logger = logging.getLogger("rag_agent.api.answer_service")


class AnswerService:
    """Answers questions from the chunks SearchService finds."""

    def __init__(self, search: SearchService, llm: LLMClient) -> None:
        self.search = search
        self.llm = llm

    async def answer(self, question: str) -> Answer:
        """An answer with its pages, or a refusal with no sources."""
        # Search is blocking, other requests go on in the meantime
        hits = await asyncio.to_thread(self.search.search, question)
        fragments = "\n\n".join(
            FRAGMENT.format(number=number, **hit.model_dump())
            for number, hit in enumerate(hits, start=1)
        )
        logger.info(
            f"Asking {self.llm.model} with {len(hits)} fragments,"
            f" at most {answer_settings.max_tokens} tokens back"
        )
        started = time.perf_counter()
        try:
            draft = await self.llm.structured(
                ANSWER_SYSTEM,
                ANSWER_USER.format(fragments=fragments, question=question),
                Draft,
                max_tokens=answer_settings.max_tokens,
                temperature=answer_settings.temperature,
            )
        except OpenAIError as error:
            logger.exception("The LLM did not answer")
            raise AnswerUnavailable(
                "The LLM is down or refused the request"
            ) from error
        except OutputParserException as error:
            logger.exception("The answer of the LLM does not fit the schema")
            raise AnswerUnavailable(
                "The LLM did not return a valid answer"
            ) from error

        logger.info(
            f"The model answered in {time.perf_counter() - started:.2f}s.,"
            f" cites fragments {draft.fragments}, missing: {draft.missing!r}"
        )
        logger.debug(f"Draft: {draft.model_dump_json()}")

        # Several fragments can be from one page, a dict keeps their order
        pages = dict.fromkeys(
            (hits[number - 1].doc_name, hits[number - 1].page)
            for number in draft.fragments
            if 1 <= number <= len(hits)
        )
        if draft.missing or not pages:
            # The text may have a number that nothing backs
            reason = (
                "the model says the fragments lack the answer"
                if draft.missing
                else "the model cites no fragment that was sent"
            )
            logger.info(f"Refused, {reason}, draft: {draft.text!r}")
            return Answer(
                text=(
                    "I don't have enough context to answer this question. "
                    f"{draft.missing or ''}"
                ).strip(),
                value=None,
                unit=None,
                period=None,
                confidence=0,
                sources=[],
            )

        cited = ", ".join(f"{doc_name} p.{page}" for doc_name, page in pages)
        logger.info(f"Answered {draft.value} {draft.unit} from {cited}")

        return Answer(
            **draft.model_dump(exclude={"fragments", "missing"}),
            sources=[
                Source(doc_name=doc_name, page=page)
                for doc_name, page in pages
            ],
        )
