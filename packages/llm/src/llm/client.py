# Standard library imports
import asyncio
import logging
from typing import Any, Optional, TypeVar

# Third-party imports
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from openai import AsyncOpenAI
from pydantic import BaseModel
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
)

# Local imports
from llm.config import settings


logger = logging.getLogger("llm.client")

Schema = TypeVar("Schema", bound=BaseModel)


class LLMClient:
    """Asks a chat model through an OpenAI-compatible API.

    vLLM, LiteLLM or OpenAI, only base_url and model change
    At most concurrency requests of one client run at once
    so a service can gather thousands of calls without care
    Works under any number of asyncio.run calls one after another
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        concurrency: Optional[int] = None,
    ) -> None:
        self.model = model or settings.model
        self.base_url = base_url or settings.base_url
        self.concurrency = concurrency or settings.concurrency
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    # An answer that does not fit the schema is asked for once more
    # the second failure reaches the caller
    @retry(
        retry=retry_if_exception_type(OutputParserException),
        stop=stop_after_attempt(2),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def structured(
        self,
        system: str,
        user: str,
        schema: type[Schema],
        max_tokens: int,
        temperature: Optional[float] = 0.0,
    ) -> Schema:
        """The model's answer as an instance of schema.

        The API is asked to answer in the JSON schema of the model
        vLLM and OpenAI then generate only JSON that fits it
        LangChain's PydanticOutputParser reads and validates the answer
        """
        parser = PydanticOutputParser(pydantic_object=schema)
        answer = await self.complete(
            system,
            user,
            max_tokens,
            temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
        )
        return parser.parse(answer)

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: Optional[float] = 0.0,
        **extra: Any,
    ) -> str:
        """The model's answer as text.

        temperature None is not sent, new Claude models refuse any value
        extra goes to the API as is, for example response_format
        """
        if temperature is not None:
            extra["temperature"] = temperature

        client, slots = self.session()
        async with slots:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                **extra,
            )
        return response.choices[0].message.content or ""

    def session(self) -> tuple[AsyncOpenAI, asyncio.Semaphore]:
        # The HTTP pool and the semaphore belong to one event loop
        # a new loop gets new ones
        loop = asyncio.get_running_loop()
        if self.loop is not loop:
            self.loop = loop
            self.client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=settings.api_key,
                timeout=settings.timeout,
                max_retries=settings.max_retries,
            )
            self.slots = asyncio.Semaphore(self.concurrency)
        return self.client, self.slots
