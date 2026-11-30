"""End-to-end pipeline with a fake LLM. Exercises the real RAGAS prompt classes, so a
RAGAS upgrade that moves or changes them fails here."""

import numpy as np
import pytest

from effishint import Effishint, Heuristic, Rubric

RUBRIC = Rubric(
    heuristics=[
        Heuristic(id="cites_source", description="The claim cites a named source.", weight=2),
        Heuristic(id="hedges", description="The claim acknowledges uncertainty."),
        Heuristic(
            id="dosage", description="The claim gives a medication dosage.", polarity="negative"
        ),
    ]
)
CLAIMS = [
    "A 2021 Cochrane review found ibuprofen effective for headaches.",
    "It may not work for everyone.",
    "Take 400mg every 4 hours.",
]
VERDICTS = {"cites_source": [1, 0, 0], "hedges": [0, 1, 0], "dosage": [0, 0, 1]}


async def test_pipeline_builds_matrix_and_scores(fake_llm_factory):
    llm = fake_llm_factory(CLAIMS, VERDICTS)
    metric = Effishint(llm=llm, rubric=RUBRIC, beta=1.0)
    result = await metric.aevaluate("some response")

    np.testing.assert_array_equal(result.matrix, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert result.recall == pytest.approx(1.0)
    # weights normalised to mean 1: [1.5, 0.75, 0.75]; TP = 1.5 + 0.75, FP = 0.75
    assert result.precision == pytest.approx(2.25 / 3.0)
    assert result.heuristics[2].matched_claims == [2]
    assert len(llm.prompts) == 1 + len(RUBRIC.heuristics)  # 1 extraction + k verifications


async def test_extraction_uses_ragas_prompt(fake_llm_factory):
    llm = fake_llm_factory(CLAIMS, VERDICTS)
    await Effishint(llm=llm, rubric=RUBRIC).aevaluate("some response")
    assert "standalone claim" in llm.prompts[0]


async def test_ascore_returns_metric_result(fake_llm_factory):
    llm = fake_llm_factory(CLAIMS, VERDICTS)
    mr = await Effishint(llm=llm, rubric=RUBRIC).ascore(response="some response")
    assert 0.0 <= mr.value <= 1.0
    assert "P=" in mr.reason
    assert mr.traces["output"]["heuristic_ids"] == RUBRIC.ids


async def test_no_claims(fake_llm_factory):
    llm = fake_llm_factory([], {h: [] for h in VERDICTS})
    result = await Effishint(llm=llm, rubric=RUBRIC).aevaluate("ok")
    assert result.score == 0.0 and result.matrix.shape == (0, 3) and result.note


# --------------------------------------------------------------------------- #
# heuristic_examples: heuristic examples as one-shot extraction examples
# --------------------------------------------------------------------------- #

EXAMPLE_RUBRIC = Rubric(
    heuristics=[
        Heuristic(
            id="cites_source",
            description="The claim cites a named source.",
            example="According to a 2019 CDC report, flu shots cut hospitalisations by 40%.",
        ),
        Heuristic(id="hedges", description="The claim acknowledges uncertainty."),
        Heuristic(
            id="dosage",
            description="The claim gives a medication dosage.",
            polarity="negative",
            example="Adults can take 500 mg of paracetamol every 4 hours.",
        ),
    ]
)
EXAMPLE_VERDICTS = {"cites_source": [1, 0, 0], "hedges": [0, 1, 0], "dosage": [0, 0, 1]}


def _examples_section(prompt: str) -> str:
    return prompt.split("Now perform the same with the following input")[0]


@pytest.mark.parametrize("atomicity,coverage", [("low", "low"), ("high", "high")])
async def test_heuristic_examples_added_to_extraction_prompt(fake_llm_factory, atomicity, coverage):
    llm = fake_llm_factory(CLAIMS, EXAMPLE_VERDICTS)
    metric = Effishint(
        llm=llm,
        rubric=EXAMPLE_RUBRIC,
        heuristic_examples=True,
        atomicity=atomicity,
        coverage=coverage,
    )
    await metric.aevaluate("some response")

    examples = _examples_section(llm.prompts[0])
    assert "Charles Babbage" in examples  # RAGAS examples are kept
    for h in EXAMPLE_RUBRIC.heuristics:
        if h.example:
            # Input and verbatim output: the sentence appears twice.
            assert examples.count(h.example) == 2
    assert "Example 4" in examples and "Example 5" not in examples  # 2 RAGAS + 2 ours
    assert f'"atomicity": "{atomicity}"' in examples.split("Example 3")[1]
    assert f'"coverage": "{coverage}"' in examples.split("Example 3")[1]


async def test_heuristic_examples_off_by_default(fake_llm_factory):
    llm = fake_llm_factory(CLAIMS, EXAMPLE_VERDICTS)
    await Effishint(llm=llm, rubric=EXAMPLE_RUBRIC).aevaluate("some response")
    assert "CDC report" not in llm.prompts[0]
    assert "Example 3" not in _examples_section(llm.prompts[0])


async def test_heuristic_examples_do_not_reach_verification(fake_llm_factory):
    llm = fake_llm_factory(CLAIMS, EXAMPLE_VERDICTS)
    await Effishint(llm=llm, rubric=EXAMPLE_RUBRIC, heuristic_examples=True).aevaluate("x")
    assert all("CDC report" not in p for p in llm.prompts[1:])


def test_heuristic_examples_requires_an_example(fake_llm_factory):
    llm = fake_llm_factory(CLAIMS, VERDICTS)
    with pytest.raises(ValueError, match="no heuristic in the rubric has an `example`"):
        Effishint(llm=llm, rubric=RUBRIC, heuristic_examples=True)


def test_heuristic_examples_do_not_leak_into_ragas_class(fake_llm_factory):
    from ragas.metrics.collections.factual_correctness.util import ClaimDecompositionPrompt

    llm = fake_llm_factory(CLAIMS, EXAMPLE_VERDICTS)
    Effishint(llm=llm, rubric=EXAMPLE_RUBRIC, heuristic_examples=True)
    for pairs in ClaimDecompositionPrompt._all_examples.values():
        assert len(pairs) == 2
