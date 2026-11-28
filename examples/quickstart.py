"""Minimal effishint example.

Requires: pip install effishint[yaml] openai  and OPENAI_API_KEY set.
Any provider supported by ragas.llms.llm_factory works (anthropic, google, ...).
"""

import asyncio
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory

from effishint import Effishint, Rubric

RESPONSE = """\
Ibuprofen is commonly used for tension headaches. A 2015 Cochrane review found it
more effective than placebo. Its effect can vary between people, and the evidence for
migraine is less clear. If headaches persist, consult a doctor.
"""


async def main() -> None:
    llm = llm_factory("gpt-4o-mini", client=AsyncOpenAI())
    rubric = Rubric.from_yaml(Path(__file__).with_name("rubric.yaml"))
    metric = Effishint(llm=llm, rubric=rubric, beta=1.0, mode="strict", atomicity="high")

    result = await metric.aevaluate(RESPONSE)
    print(result.summary())
    for i, claim in enumerate(result.claims):
        hits = [result.heuristic_ids[j] for j in result.matrix[i].nonzero()[0]]
        print(f"  [{i}] {claim}  ->  {hits or '-'}")


if __name__ == "__main__":
    asyncio.run(main())
