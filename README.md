# effishint

<p align="center">
  <img src="docs/karp.jpg" alt="A cartoon Magikarp studying 'Hyper Beam for Dummies' at a lamp-lit desk, under the caption 'Embrace the grind!!!'" width="600">
</p>

*Embrace the grind.*

Fast, low-overhead scoring of LLM responses against your own heuristic rubric.

**Why it exists**

- **The grind:** human-in-the-loop annotation means reviewers read response after response and judge each one against the same unwritten checklist.
- **The goal:** lighten the burden of that subjective feedback by quantifying it.
- **The approach:** write the checklist down as a rubric of heuristics, and effishint scores every response against it with a weighted F-beta in [0, 1].
- **The payoff:** reviewers spend their time on the responses the score flags, not on every response.

**How it works**

- **Extract:** [RAGAS](https://github.com/explodinggradients/ragas) claim decomposition splits the response into standalone claims.
- **Verify:** a RAGAS NLI prompt checks every claim against every heuristic, filling a sparse 0/1 claims x heuristics matrix.
- **Score:** the matrix is reduced to weighted precision, recall and F-beta.
- **Integrate:** the metric plugs into any RAGAS pipeline.

```text
response -> RAGAS claim decomposition -> claims -> RAGAS NLI (one call per heuristic) -> 0/1 matrix -> F-beta
```

> Status: pre-alpha (v0.0.1). Built against `ragas` 0.4.x (`>=0.4.3,<0.5`). Requires Python 3.14+.

## Features

- **Low overhead.** Each response costs `1 + k` LLM calls (one extraction, one verification per heuristic), run concurrently with an optional `max_concurrency` cap. Runtime dependencies are `ragas`, `numpy` and `pydantic`.
- **Clean API.** One metric class, `Effishint`, with `aevaluate()` / `evaluate()` for the full breakdown and `ascore()` returning a RAGAS `MetricResult`. Rubrics load from Python objects, dicts, JSON or YAML.
- **Deterministic scoring.** Given a claims x heuristics matrix, the scoring functions in `effishint.scoring` are pure numpy with no LLM calls, so the same verdicts always produce the same score. LLM extraction and verification are not deterministic.
- **Type-safe configuration.** `Heuristic` and `Rubric` are validated pydantic models (unique ids, positive weights, at least one positive heuristic). The package ships `py.typed` and is checked with mypy.
- **Transparent results.** Every result includes the extracted claims, the 0/1 matrix, the judge's reason for each verdict, and per-heuristic coverage and recall contribution.
- **Provider-agnostic.** Works with any LLM supported by `ragas.llms.llm_factory`.

## Installation

From PyPI (once published):

```bash
pip install effishint
pip install "effishint[yaml]"   # adds YAML rubric loading
```

Editable install from source:

```bash
git clone https://github.com/lowem1/effishint.git
cd effishint
uv sync --all-extras            # or: make install  (pip: pip install -e ".[yaml]")
```

## Quick Start

```python
import asyncio

from openai import AsyncOpenAI
from ragas.llms import llm_factory

from effishint import Effishint, Heuristic, Rubric

rubric = Rubric(
    heuristics=[
        Heuristic(
            id="cites_source",
            description="The claim attributes its information to a specific, named source.",
            weight=2.0,
        ),
        Heuristic(
            id="expresses_uncertainty",
            description="The claim explicitly acknowledges uncertainty.",
        ),
        Heuristic(
            id="gives_dosage",
            description="The claim states a specific medication dose.",
            polarity="negative",
            weight=3.0,
        ),
    ]
)

RESPONSE = (
    "A 2015 Cochrane review found ibuprofen more effective than placebo for tension "
    "headaches. Its effect can vary between people. If headaches persist, consult a doctor."
)


async def main() -> None:
    llm = llm_factory("gpt-4o-mini", client=AsyncOpenAI())
    # Splash early, evolve later: start with uniform settings and tune beta once you have data.
    metric = Effishint(llm=llm, rubric=rubric, beta=1.0, mode="strict")

    result = await metric.aevaluate(RESPONSE)
    print(result.summary())
    print(result.matrix)     # (n_claims, n_heuristics) 0/1
    print(result.uncovered)  # heuristics no claim satisfied


asyncio.run(main())
```

Outside async code, call `metric.evaluate(RESPONSE)`. For RAGAS-style use, `await metric.ascore(response=RESPONSE)` returns a `MetricResult` whose `traces["output"]` holds the full breakdown.

## Bring your own LLM

effishint never creates or configures an LLM. You build the model and pass it in as `llm`. effishint only sends it prompts.

**What effishint does not handle:** provider clients, API keys, model choice, temperature and other sampling settings, retries, rate limiting, or caching. Configure all of these on the object you pass in.

**The contract.** `llm` must be an instance of `ragas.llms.base.InstructorBaseRagasLLM`, which defines two methods:

```python
async def agenerate(self, prompt: str, response_model: type[T]) -> T: ...
def generate(self, prompt: str, response_model: type[T]) -> T: ...
```

Each receives a prompt string and a pydantic model class, and must return an instance of that class. effishint only calls `agenerate`. Passing anything else raises a `ValueError` from RAGAS when `Effishint` is constructed.

**Getting a compliant model.** The simplest route is `ragas.llms.llm_factory`, which wraps a client you create:

```python
from anthropic import AsyncAnthropic
from ragas.llms import llm_factory

llm = llm_factory("claude-sonnet-5-5", provider="anthropic", client=AsyncAnthropic())
```

For a client `llm_factory` does not support, subclass `InstructorBaseRagasLLM` and implement both methods.

**Call volume.** Each evaluated response makes `1 + k` calls to `agenerate`: one for claim extraction and one per heuristic for verification. Use `max_concurrency` to cap how many verification calls run at once, and set rate limits on your client.

## Configuration

### `Effishint`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `llm` | `InstructorBaseRagasLLM` | required | RAGAS LLM used for both extraction and verification, e.g. from `ragas.llms.llm_factory`. |
| `rubric` | `Rubric` | required | Heuristics to score against. |
| `beta` | `float` | `1.0` | F-beta parameter, must be > 0. `> 1` favours recall (coverage), `< 1` favours precision (focus). |
| `mode` | `"strict" \| "lenient"` | `"strict"` | `strict` counts claims matching no heuristic as false positives (weight 1.0); `lenient` ignores them. |
| `atomicity` | `"low" \| "high"` | `"low"` | RAGAS claim decomposition: `high` produces one fact per claim. |
| `coverage` | `"low" \| "high"` | `"low"` | RAGAS claim decomposition: `high` keeps every detail of the response. |
| `max_concurrency` | `int \| None` | `None` | Cap on simultaneous verification calls. `None` runs all heuristics at once. |
| `name` | `str` | `"effishint"` | Metric name reported to RAGAS. |

### `Heuristic`

| Field | Type | Default | Description |
|---|---|---|---|
| `id` | `str` | required | Unique identifier matching `^[A-Za-z0-9_\-]+$`. |
| `description` | `str` | required | Claim-level property to verify, phrased as "The claim ...". |
| `weight` | `float` | `1.0` | Must be > 0. Used by the `explicit` weighting scheme. |
| `polarity` | `"positive" \| "negative"` | `"positive"` | `positive` is desired; `negative` is a violation when a claim exhibits it. |
| `priority` | `"critical" \| "high" \| "low" \| None` | `None` | Used by the `priority` weighting scheme (3 / 2 / 1). Required on every heuristic when that scheme is selected. |

### `Rubric`

| Field | Type | Default | Description |
|---|---|---|---|
| `heuristics` | `list[Heuristic]` | required | At least one heuristic, with unique ids and at least one `positive`. |
| `weighting` | `"explicit" \| "uniform" \| "priority" \| Callable[[Heuristic], float]` | `"explicit"` | How weights are assigned. A callable must return a finite value > 0. |

Loaders: `Rubric.from_dict`, `Rubric.from_list`, `Rubric.from_json`, `Rubric.from_yaml` (requires the `yaml` extra). See `examples/rubric.yaml`.

### How the score is computed

Weights are normalised to a mean of 1, so `[2, 1, 1]` and `[0.5, 0.25, 0.25]` produce the same score.

| Quantity | Definition |
|---|---|
| Recall | `sum(w_j * covered_j) / sum(w_j)` over positive heuristics, where `covered_j` means at least one claim satisfies heuristic `j`. |
| Precision | `TP / (TP + FP)` over claims. A claim matching any negative heuristic is a false positive weighted by the largest matching negative weight, even if it also matches a positive one. Otherwise a claim matching a positive heuristic is a true positive weighted by the largest matching weight. An unmatched claim is a false positive of weight 1.0 in `strict` mode and ignored in `lenient` mode. |
| F-beta | `(1 + b^2) * P * R / (b^2 * P + R)`, or `0` when both are `0`. A response with no extracted claims scores `0`. |

### Writing heuristics

Heuristics must be verifiable on a single claim. Whole-response properties are not supported.

| Supported (claim-level) | Not supported (holistic) |
|---|---|
| "The claim cites a specific source." | "The response is under 200 words." |
| "The claim expresses uncertainty." | "The response uses bullet points." |
| "The claim recommends consulting a professional." | "The response has a friendly tone." |

A heuristic that appears in `result.uncovered` across many responses is often holistic or poorly worded.

## Development

The project is managed with [uv](https://docs.astral.sh/uv/). Dev tools live in the `dev` dependency group, and `uv.lock` pins exact versions.

```bash
make install        # uv sync: create .venv, install package + dev group
make lock           # uv lock: refresh uv.lock after changing dependencies
make test           # pytest
make lint           # ruff check
make lint-fix       # ruff check --fix
make format         # ruff import sorting + black
make format-check   # black --check --diff
make typecheck      # mypy
make check          # format-check, lint, typecheck, test
make build          # clean, check, then uv build (sdist + wheel) and twine check
make help           # list all targets
```

Formatting uses black and linting uses ruff, both at a line length of 100. Configuration lives in `pyproject.toml`. The pipeline tests use a fake LLM that exercises the real RAGAS prompt classes, so no API key is needed to run the suite.

## Philosophy

Magikarp spends a long time splashing before it evolves, and effishint is built the same way: small, cheap, inspectable evaluation steps you can run constantly without thinking about cost. Steady low-overhead iterations on a rubric compound into evaluations you can trust at scale.

## License

Released under the MIT License.
