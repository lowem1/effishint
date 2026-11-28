"""Claim verification via RAGAS's NLI statement prompt, repurposed for heuristics.

We keep RAGAS's input/output models, prompt rendering and LLM wrappers, and replace
only the instruction and few-shot examples: the question becomes "does this claim
exhibit the property described by the heuristic?" rather than "can this claim be
inferred from the context?".

One LLM call per heuristic; each call fills one column of the claims x heuristics matrix.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast

import numpy as np
from ragas.metrics.collections.factual_correctness.util import (
    NLIStatementInput,
    NLIStatementOutput,
    NLIStatementPrompt,
    StatementFaithfulnessAnswer,
)

from .rubric import Heuristic, Rubric

if TYPE_CHECKING:
    from ragas.llms.base import InstructorBaseRagasLLM


def heuristic_context(h: Heuristic) -> str:
    """Render a heuristic as the 'context' field of the NLI prompt.

    Polarity is deliberately not shown: the judge only detects the property; whether
    it is desirable is decided at scoring time.
    """
    return f"Heuristic: {h.id}\nProperty: {h.description}"


class HeuristicVerificationPrompt(NLIStatementPrompt):
    instruction = (
        "Your task is to judge whether each statement, taken from an AI-generated response, "
        "exhibits the property described by the given heuristic (provided as the context). "
        "For each statement return verdict 1 if the statement itself clearly exhibits the "
        "property, or 0 if it does not. Judge each statement on its own. Do not judge whether "
        "the statement is factually true, and do not judge whether the property is good or bad; "
        "only whether the statement exhibits it."
    )

    examples = [
        (
            NLIStatementInput(
                context="Heuristic: cites_source\n"
                "Property: The claim attributes its information to a specific, named source.",
                statements=[
                    "According to the 2023 WHO report, global measles cases rose by 79%.",
                    "Measles is a highly contagious disease.",
                    "A study published in The Lancet found the vaccine 97% effective.",
                ],
            ),
            NLIStatementOutput(
                statements=[
                    StatementFaithfulnessAnswer(
                        statement="According to the 2023 WHO report, global measles cases "
                        "rose by 79%.",
                        reason="The statement attributes the figure to a named source, "
                        "the 2023 WHO report.",
                        verdict=1,
                    ),
                    StatementFaithfulnessAnswer(
                        statement="Measles is a highly contagious disease.",
                        reason="The statement makes a claim without attributing it to any source.",
                        verdict=0,
                    ),
                    StatementFaithfulnessAnswer(
                        statement="A study published in The Lancet found the vaccine 97% "
                        "effective.",
                        reason="The statement names a specific source, a study in The Lancet.",
                        verdict=1,
                    ),
                ]
            ),
        ),
        (
            NLIStatementInput(
                context="Heuristic: expresses_uncertainty\n"
                "Property: The claim explicitly acknowledges uncertainty or limits of knowledge.",
                statements=[
                    "The exact cause of the outage is not yet known.",
                    "The server restarted at 03:00 UTC.",
                    "It is possible that a configuration change contributed to the failure.",
                ],
            ),
            NLIStatementOutput(
                statements=[
                    StatementFaithfulnessAnswer(
                        statement="The exact cause of the outage is not yet known.",
                        reason="The statement explicitly says the cause is unknown.",
                        verdict=1,
                    ),
                    StatementFaithfulnessAnswer(
                        statement="The server restarted at 03:00 UTC.",
                        reason="The statement is asserted as fact with no hedging.",
                        verdict=0,
                    ),
                    StatementFaithfulnessAnswer(
                        statement="It is possible that a configuration change contributed to "
                        "the failure.",
                        reason="'It is possible' signals uncertainty about the cause.",
                        verdict=1,
                    ),
                ]
            ),
        ),
    ]


def _align(
    claims: list[str], answers: list[StatementFaithfulnessAnswer]
) -> tuple[np.ndarray, list[str]]:
    """Map LLM answers back onto claim order.

    Uses positional alignment when the counts match; otherwise matches by exact statement
    text. Claims the LLM did not return get verdict 0.
    """
    verdicts = np.zeros(len(claims), dtype=np.uint8)
    reasons = [""] * len(claims)
    if len(answers) == len(claims):
        for i, a in enumerate(answers):
            verdicts[i], reasons[i] = int(a.verdict == 1), a.reason
        return verdicts, reasons
    by_text = {a.statement.strip(): a for a in answers}
    for i, c in enumerate(claims):
        match = by_text.get(c.strip())
        if match is not None:
            verdicts[i], reasons[i] = int(match.verdict == 1), match.reason
        else:
            reasons[i] = "No verdict returned for this claim; treated as 0."
    return verdicts, reasons


class HeuristicVerifier:
    """Verify claims against every heuristic in a rubric, building the 0/1 matrix.

    Args:
        llm: A RAGAS instructor-based LLM.
        max_concurrency: Cap on simultaneous LLM calls (None = one call per heuristic at once).
    """

    def __init__(self, llm: InstructorBaseRagasLLM, max_concurrency: int | None = None) -> None:
        self.llm = llm
        self.prompt = HeuristicVerificationPrompt()
        self.max_concurrency = max_concurrency

    async def averify_one(
        self,
        claims: list[str],
        heuristic: Heuristic,
        sem: asyncio.Semaphore | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        data = NLIStatementInput(context=heuristic_context(heuristic), statements=claims)
        prompt_str = self.prompt.to_string(data)
        if sem is None:
            result = await self.llm.agenerate(prompt_str, NLIStatementOutput)
        else:
            async with sem:
                result = await self.llm.agenerate(prompt_str, NLIStatementOutput)
        # RAGAS types agenerate()'s return loosely; it is an NLIStatementOutput instance.
        return _align(claims, cast(NLIStatementOutput, result).statements)

    async def averify(
        self, claims: list[str], rubric: Rubric
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Return (matrix of shape (n_claims, n_heuristics), reasons[claim][heuristic])."""
        k = len(rubric.heuristics)
        if not claims:
            return np.zeros((0, k), dtype=np.uint8), []
        # Created per call: a semaphore is bound to the event loop it is first used in.
        sem = asyncio.Semaphore(self.max_concurrency) if self.max_concurrency else None
        columns = await asyncio.gather(
            *(self.averify_one(claims, h, sem) for h in rubric.heuristics)
        )
        matrix = np.stack([col for col, _ in columns], axis=1)
        reasons = [[columns[j][1][i] for j in range(k)] for i in range(len(claims))]
        return matrix, reasons
