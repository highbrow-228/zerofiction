# Standard library imports
from typing import Optional

# Local imports
from evals.judge.prompts import CORRECTNESS_V1_SYSTEM, CORRECTNESS_V1_USER
from evals.judge_settings import judge_settings
from evals.models import Judgement
from llm.client import LLMClient


class Judge:
    """Compares an answer with the reference of the golden set.

    The model is GPT, another family than the Claude that answers
    Traps have no reference, their refusals are counted in code
    """

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient(
            model=judge_settings.model,
            base_url=judge_settings.url,
        )

    async def correctness(
        self, question: str, reference: str, answer: str
    ) -> Judgement:
        return await self.llm.structured(
            CORRECTNESS_V1_SYSTEM,
            CORRECTNESS_V1_USER.format(
                question=question, reference=reference, answer=answer
            ),
            Judgement,
            max_tokens=judge_settings.max_tokens,
            temperature=judge_settings.temperature,
        )
