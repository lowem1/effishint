"""The Effishint metric: RAGAS extraction -> RAGAS verification -> weighted F-beta."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult

from .extract import ClaimExtractor, Level
from .result import EffishintResult, HeuristicReport
from .rubric import Rubric
from .scoring import Mode, score_matrix
from .verify import HeuristicVerifier

if TYPE_CHECKING:
    from ragas.llms.base import InstructorBaseRagasLLM


class Effishint(BaseMetric):
    """Score an LLM response against a heuristic rubric.

    Usage:
        >>> from openai import AsyncOpenAI
        >>> from ragas.llms import llm_factory
        >>> llm = llm_factory("gpt-4o-mini", client=AsyncOpenAI())
        >>> metric = Effishint(llm=llm, rubric=rubric, beta=1.0)
        >>> result = await metric.aevaluate(response="...")   # full EffishintResult
        >>> mr = await metric.ascore(response="...")          # RAGAS MetricResult

    Args:
        llm: A RAGAS instructor-based LLM, used for both extraction and verification.
        rubric: The heuristics to score against.
        beta: F-beta parameter. >1 favours recall (coverage), <1 favours precision (focus).
        mode: "strict" counts claims matching no heuristic against precision; "lenient"
            ignores them.
        atomicity / coverage: RAGAS claim decomposition granularity ("low" | "high").
        heuristic_examples: Add each heuristic's ``example`` to the extraction prompt as a
            one-shot example, so decomposition keeps that kind of wording intact. Requires
            at least one heuristic with an ``example``. Verification is unaffected.
        max_concurrency: Cap on simultaneous verification calls.
    """

    llm: InstructorBaseRagasLLM

    def __init__(
        self,
        llm: InstructorBaseRagasLLM,
        rubric: Rubric,
        beta: float = 1.0,
        mode: Mode = "strict",
        atomicity: Level = "low",
        coverage: Level = "low",
        heuristic_examples: bool = False,
        max_concurrency: int | None = None,
        name: str = "effishint",
        **kwargs,
    ) -> None:
        if not isinstance(beta, (int, float)) or beta <= 0:
            raise ValueError("beta must be a positive number.")
        if mode not in ("strict", "lenient"):
            raise ValueError("mode must be 'strict' or 'lenient'.")
        self.llm = llm
        self.rubric = rubric
        self.beta = float(beta)
        self.mode: Literal["strict", "lenient"] = mode
        if heuristic_examples and not rubric.examples:
            raise ValueError(
                "heuristic_examples=True, but no heuristic in the rubric has an `example`."
            )
        self.heuristic_examples = heuristic_examples
        self.extractor = ClaimExtractor(
            llm,
            atomicity=atomicity,
            coverage=coverage,
            examples=rubric.examples if heuristic_examples else (),
        )
        self.verifier = HeuristicVerifier(llm, max_concurrency=max_concurrency)
        super().__init__(name=name, **kwargs)

    async def aevaluate(self, response: str) -> EffishintResult:
        if not response or not response.strip():
            raise ValueError("response is empty.")
        claims = await self.extractor.aextract(response)
        matrix, reasons = await self.verifier.averify(claims, self.rubric)
        return self._build_result(claims, matrix, reasons)

    def evaluate(self, response: str) -> EffishintResult:
        """Synchronous wrapper around :meth:`aevaluate`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aevaluate(response))
        raise RuntimeError("Cannot call evaluate() from a running event loop; use aevaluate().")

    async def ascore(self, response: str) -> MetricResult:  # type: ignore[override]
        result = await self.aevaluate(response)
        # RAGAS only allows the trace keys "input" and "output".
        return MetricResult(
            value=result.score,
            reason=result.summary(),
            traces={"input": {"response": response}, "output": result.to_dict()},
        )

    def _build_result(self, claims, matrix, reasons) -> EffishintResult:
        weights = self.rubric.weights()
        positive = self.rubric.positive_mask
        s = score_matrix(matrix, weights, positive, beta=self.beta, mode=self.mode)
        pos_total = float(weights[positive].sum())

        reports = [
            HeuristicReport(
                id=h.id,
                polarity=h.polarity,
                weight=float(weights[j]),
                covered=bool(s.covered[j]),
                matched_claims=[int(i) for i in matrix[:, j].nonzero()[0]],
                recall_contribution=(
                    float(weights[j]) / pos_total
                    if h.polarity == "positive" and s.covered[j]
                    else 0.0
                ),
            )
            for j, h in enumerate(self.rubric.heuristics)
        ]
        return EffishintResult(
            score=s.fbeta,
            precision=s.precision,
            recall=s.recall,
            beta=self.beta,
            mode=self.mode,
            claims=claims,
            heuristic_ids=self.rubric.ids,
            matrix=matrix,
            reasons=reasons,
            heuristics=reports,
            note=None if claims else "No claims were extracted from the response; score is 0.",
        )
