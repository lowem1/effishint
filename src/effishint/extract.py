"""Claim extraction via RAGAS's claim decomposition prompt.

All imports of RAGAS internals for extraction live in this module so that an
upstream reorganisation only breaks one file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

from ragas.metrics.collections.factual_correctness.util import (
    ClaimDecompositionInput,
    ClaimDecompositionOutput,
    ClaimDecompositionPrompt,
)

if TYPE_CHECKING:
    from ragas.llms.base import InstructorBaseRagasLLM

Level = Literal["low", "high"]


class ClaimExtractor:
    """Decompose a response into standalone claims using RAGAS.

    Args:
        llm: A RAGAS instructor-based LLM (e.g. from ``ragas.llms.llm_factory``).
        atomicity: "low" = fewer, broader claims; "high" = one fact per claim.
        coverage: "low" = may drop minor details; "high" = keep everything in the response.
    """

    def __init__(
        self,
        llm: InstructorBaseRagasLLM,
        atomicity: Level = "low",
        coverage: Level = "low",
    ) -> None:
        self.llm = llm
        self.atomicity = atomicity
        self.coverage = coverage
        self.prompt = ClaimDecompositionPrompt()

    async def aextract(self, response: str) -> list[str]:
        data = ClaimDecompositionInput(
            response=response, atomicity=self.atomicity, coverage=self.coverage
        )
        result = await self.llm.agenerate(self.prompt.to_string(data), ClaimDecompositionOutput)
        # RAGAS types agenerate()'s return loosely; it is a ClaimDecompositionOutput instance.
        claims = cast(ClaimDecompositionOutput, result).claims
        return [c.strip() for c in claims if c and c.strip()]
