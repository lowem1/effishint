"""Test fixtures: a scripted fake LLM that satisfies RAGAS's InstructorBaseRagasLLM."""

import asyncio

import pytest


def _make_fake_llm_class():
    from ragas.llms.base import InstructorBaseRagasLLM

    class FakeLLM(InstructorBaseRagasLLM):
        """Returns canned outputs keyed by response model; records every prompt."""

        def __init__(self, claims, verdicts_by_heuristic):
            self.claims = claims
            self.verdicts = verdicts_by_heuristic  # {heuristic_id: [0/1 per claim]}
            self.prompts = []

        async def agenerate(self, prompt, response_model):
            self.prompts.append(prompt)
            name = response_model.__name__
            if name == "ClaimDecompositionOutput":
                return response_model(claims=self.claims)
            if name == "NLIStatementOutput":
                # Only look at the real input, not the few-shot examples above it.
                live_input = prompt.split("Now perform the same with the following input")[-1]
                hid = next(h for h in self.verdicts if f"Heuristic: {h}\\n" in live_input)
                return response_model(
                    statements=[
                        {"statement": c, "reason": f"fake {hid}", "verdict": v}
                        for c, v in zip(self.claims, self.verdicts[hid], strict=True)
                    ]
                )
            raise AssertionError(f"unexpected response model {name}")

        def generate(self, prompt, response_model):
            return asyncio.run(self.agenerate(prompt, response_model))

    return FakeLLM


@pytest.fixture
def fake_llm_factory():
    pytest.importorskip("ragas")
    return _make_fake_llm_class()
