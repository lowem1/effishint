"""Minimal effishint example on AWS Bedrock (via LiteLLM + Instructor).

Requires: pip install effishint[yaml]  and AWS_BEARER_TOKEN_BEDROCK set.

The client wraps litellm.acompletion (not litellm.completion): effishint only calls
agenerate(), and ragas' InstructorLLM.agenerate raises TypeError on a sync client.
"""

import asyncio
import os
from pathlib import Path

import instructor
import litellm
from pydantic import BaseModel
from ragas.llms.base import InstructorLLM

from effishint import Effishint, Rubric

MODEL = "bedrock/google.gemma-3-27b-it"

RESPONSE = """\
Ibuprofen is commonly used for tension headaches. A 2015 Cochrane review found it
more effective than placebo. Its effect can vary between people, and the evidence for
migraine is less clear. If headaches persist, consult a doctor.
"""


class Joke(BaseModel):
    setup: str
    punchline: str


def build_llm() -> InstructorLLM:
    os.environ["AWS_REGION_NAME"] = "us-east-2"
    if not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        raise ValueError("Set AWS_BEARER_TOKEN_BEDROCK in your environment first.")

    # MD_JSON mode handles models that wrap their JSON in markdown fences.
    client = instructor.from_litellm(
        litellm.acompletion,
        mode=instructor.Mode.MD_JSON,
    )
    return InstructorLLM(
        model=MODEL,
        provider="bedrock",
        client=client,
        temperature=0.2,  # Lower temperature prevents extra conversational filler
        max_tokens=4096,  # ragas default of 1024 can truncate claim extraction
    )


async def main() -> None:
    llm = build_llm()

    # Smoke test: one structured call to confirm credentials, model access and parsing.
    joke = await llm.agenerate(
        "Tell me a quick programming joke. Return ONLY valid JSON matching the schema.",
        response_model=Joke,
    )
    print(f"Setup: {joke.setup}")
    print(f"Punchline: {joke.punchline}")

    rubric = Rubric.from_yaml(Path(__file__).with_name("rubric.yaml"))
    metric = Effishint(
        llm=llm,
        rubric=rubric,
        beta=1.0,
        mode="strict",
        atomicity="high",
        # Each heuristic's `example` in rubric.yaml becomes a one-shot extraction example,
        # so decomposition keeps hedges and named sources inside the claims.
        heuristic_examples=True,
    )

    result = await metric.aevaluate(RESPONSE)
    print(result.summary())
    for i, claim in enumerate(result.claims):
        hits = [result.heuristic_ids[j] for j in result.matrix[i].nonzero()[0]]
        print(f"  [{i}] {claim}  ->  {hits or '-'}")


if __name__ == "__main__":
    asyncio.run(main())
