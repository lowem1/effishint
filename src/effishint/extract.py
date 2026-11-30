"""Claim extraction via RAGAS's claim decomposition prompt.

All imports of RAGAS internals for extraction live in this module so that an
upstream reorganisation only breaks one file.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

from ragas.metrics.collections.factual_correctness.util import (
    ClaimDecompositionInput,
    ClaimDecompositionOutput,
    ClaimDecompositionPrompt,
)

if TYPE_CHECKING:
    from ragas.llms.base import InstructorBaseRagasLLM

Level = Literal["low", "high"]


def with_examples(prompt: ClaimDecompositionPrompt, examples: Sequence[str]) -> None:
    """Append one-shot examples to every atomicity/coverage example set of ``prompt``.

    Each example sentence becomes an (input, output) pair whose output keeps the sentence
    verbatim as a single claim. RAGAS picks the example set matching the request's
    atomicity/coverage at render time, so each pair is built with that set's levels.
    The table is replaced on this instance only, never on the RAGAS class.
    """
    prompt._all_examples = {
        (atomicity, coverage): [
            *pairs,
            *(
                (
                    ClaimDecompositionInput(response=ex, atomicity=atomicity, coverage=coverage),
                    ClaimDecompositionOutput(claims=[ex]),
                )
                for ex in examples
            ),
        ]
        for (atomicity, coverage), pairs in prompt._all_examples.items()
    }


class ClaimExtractor:
    """Decompose a response into standalone claims using RAGAS.

    Args:
        llm: A RAGAS instructor-based LLM (e.g. from ``ragas.llms.llm_factory``).
        atomicity: "low" = fewer, broader claims; "high" = one fact per claim.
        coverage: "low" = may drop minor details; "high" = keep everything in the response.
        examples: Extra one-shot example sentences, each kept verbatim as one claim. Used
            to stop decomposition from stripping wording a heuristic looks for (a hedge,
            an attribution). Added after the RAGAS examples.
    """

    def __init__(
        self,
        llm: InstructorBaseRagasLLM,
        atomicity: Level = "low",
        coverage: Level = "low",
        examples: Sequence[str] = (),
    ) -> None:
        self.llm = llm
        self.atomicity = atomicity
        self.coverage = coverage
        self.examples = [e.strip() for e in examples if e and e.strip()]
        self.prompt = ClaimDecompositionPrompt()
        if self.examples:
            with_examples(self.prompt, self.examples)

    async def aextract(self, response: str) -> list[str]:
        data = ClaimDecompositionInput(
            response=response, atomicity=self.atomicity, coverage=self.coverage
        )
        result = await self.llm.agenerate(self.prompt.to_string(data), ClaimDecompositionOutput)
        # RAGAS types agenerate()'s return loosely; it is a ClaimDecompositionOutput instance.
        claims = cast(ClaimDecompositionOutput, result).claims
        return [c.strip() for c in claims if c and c.strip()]
