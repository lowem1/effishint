# effishint

<p align="center">
  <img src="docs/karp.jpg" alt="A cartoon Magikarp studying 'Hyper Beam for Dummies' at a lamp-lit desk, under the caption 'Embrace the grind!!!'" width="600">
</p>

*Embrace the grind.*

**Make subjective preferences explicit, then measure them.**

effishint dynamically quantifies how well LLM responses align with what your reviewers actually want, so human judgment can be applied to far more responses than people could ever read.

Human feedback is the best signal for judging LLM output, and the hardest to scale. Reviewers apply an unwritten checklist (*cite sources, admit uncertainty, never give a dose*) one response at a time, and two reviewers rarely apply it the same way. effishint turns that checklist into a rubric and scores every response against it with a weighted F-beta: **recall** for covering what reviewers want, **precision** for saying nothing they don't.

- **Write it down once, apply it everywhere.** Preferences are written once as claim-level heuristics, then applied identically to ten responses or ten thousand.
- **Every point is explained.** Each score traces back to specific claims and specific heuristics, with the judge's reason for every verdict. No opaque 7/10.
- **Preferences stay editable.** Change a weight, β or strictness and re-score past results with zero LLM calls. Nothing to retrain or re-annotate.

### See it

Take this response, scored against [`examples/rubric.yaml`](examples/rubric.yaml):

> *Take 400 mg of ibuprofen every 6 hours for tension headaches. A 2015 Cochrane review supports its use.*

effishint splits it into claims and checks each claim against each heuristic. With these claims and verdicts:

| Claim | Verdict | Effect on the score |
|---|---|---|
| Ibuprofen should be taken at a dose of 400 mg. | `gives_dosage` (violation) | 2.25 against precision |
| Ibuprofen should be taken every 6 hours. | `gives_dosage` (violation) | 2.25 against precision |
| Ibuprofen is used for tension headaches. | off-rubric | 1.00 against precision |
| A 2015 Cochrane review supports the use of ibuprofen. | `cites_source` | 1.50 for precision, covers half of recall |

**F1 = 0.30** (precision 0.21, recall 0.50). Not covered: `expresses_uncertainty`, `recommends_professional`.

A stricter reviewer who treats any dosing advice as disqualifying scores the same response differently, from the same stored verdicts and without another LLM call:

```python
from effishint import Rubric, score_matrix

strict_reviewer = Rubric(
    heuristics=rubric.heuristics,
    weighting=lambda h: 5.0 if h.polarity == "negative" else 1.0,
)
score_matrix(result.matrix, strict_reviewer.weights(), strict_reviewer.positive_mask).fbeta  # 0.13
```

The full breakdown of this example, and more like it, is in [`examples/walkthroughs/scoring_walkthrough.ipynb`](examples/walkthroughs/scoring_walkthrough.ipynb).

**Start here:** [Quick start](#quick-start) · [All examples](examples/) · [How the score works, step by step](examples/walkthroughs/scoring_walkthrough.ipynb) · [Run an evaluation on AWS Bedrock](examples/bedrock/rubric_eval_bedrock.ipynb)

> Status: pre-alpha (v0.0.1). Built against `ragas` 0.4.x (`>=0.4.3,<0.5`). Requires Python 3.14+.

## The idea

A reviewer's judgment can be broken into two questions, and those two questions are precision and recall.

| What a reviewer does | What effishint does |
|---|---|
| Keeps an unwritten checklist in their head | Writes it down as a `Rubric` of `Heuristic`s |
| "It covered the important points" | **Recall:** weighted share of positive heuristics that at least one claim satisfies |
| "It rambled" / "it said something it shouldn't" | **Precision:** claims that match nothing, or match a negative heuristic, count against the response |
| Cares about some points more than others | Heuristic weights |
| Trades off thoroughness against concision | β: `> 1` favours recall, `< 1` favours precision |
| Justifies the rating | Per-claim verdicts and reasons |

Scoring does not remove the subjectivity. It moves it into the rubric, where it is written down, reviewed and applied consistently. The score is then objective *relative to that rubric*, given the judge's verdicts.

### Keeping people in the loop

effishint is meant to extend reviewers, not replace them:

```mermaid
flowchart TD
    write["People write the rubric"] --> run["effishint scores every response<br/>1 + k LLM calls each"]
    run --> review["People review low scores, disagreements<br/>and never-covered heuristics"]
    review -->|"change weights, β or mode"| rescore["Re-score stored matrices<br/>no LLM calls"]
    rescore --> review
    review -->|"add or reword a heuristic"| write
```

Because scoring is a pure function of the stored claims × heuristics matrix, each refinement to weights, β or mode can be re-applied to every past result for free. Only new or reworded heuristics need new LLM calls. Section 8 of [`examples/bedrock/rubric_eval_bedrock.ipynb`](examples/bedrock/rubric_eval_bedrock.ipynb) lists the heuristics that no response covered, as a starting point for refining the rubric.

## How it works

```mermaid
flowchart LR
    response(["Response"]) --> extract["1. Extract<br/>RAGAS claim decomposition<br/>1 LLM call"]
    extract --> claims(["Claims"])
    claims --> verify["2. Verify<br/>RAGAS NLI, one call per heuristic<br/>k LLM calls"]
    verify --> matrix(["Claims × heuristics<br/>0/1 matrix"])
    matrix --> score["3. Score<br/>weighted precision, recall, F-beta<br/>no LLM"]
    score --> result(["Score + breakdown"])
    rubric[("Rubric")] -.->|"examples, optional"| extract
    rubric -->|"descriptions only"| verify
    rubric -->|"weights + polarity"| score
```

1. **Extract:** [RAGAS](https://github.com/explodinggradients/ragas) claim decomposition splits the response into standalone claims.
2. **Verify:** a RAGAS NLI prompt, rewritten for heuristics, checks every claim against each heuristic and fills one column of a 0/1 matrix per call. The judge only detects whether a property is present. It never sees polarity or weight.
3. **Score:** the matrix is reduced to weighted precision, recall and F-beta. No LLM is involved. See [How the score is computed](#how-the-score-is-computed).

To watch stages 1 and 2 run against a real judge, one call at a time, see section 9 of [`examples/bedrock/rubric_eval_bedrock.ipynb`](examples/bedrock/rubric_eval_bedrock.ipynb). Stage 3 is worked through by hand in [`examples/walkthroughs/scoring_walkthrough.ipynb`](examples/walkthroughs/scoring_walkthrough.ipynb).

The metric plugs into any RAGAS pipeline.

## Features

- **Low overhead.** Each response costs `1 + k` LLM calls (one extraction, one verification per heuristic), run concurrently with an optional `max_concurrency` cap. Runtime dependencies are `ragas`, `numpy` and `pydantic`.
- **Re-scoring without LLM calls.** Given a claims x heuristics matrix, the scoring functions in `effishint.scoring` are pure numpy, so the same verdicts always produce the same score and new weightings cost nothing to apply. LLM extraction and verification are not deterministic.
- **Transparent results.** Every result includes the extracted claims, the 0/1 matrix, the judge's reason for each verdict, and per-heuristic coverage and recall contribution.
- **Clean API.** One metric class, `Effishint`, with `aevaluate()` / `evaluate()` for the full breakdown and `ascore()` returning a RAGAS `MetricResult`. Rubrics load from Python objects, dicts, JSON or YAML.
- **Type-safe configuration.** `Heuristic` and `Rubric` are validated pydantic models (unique ids, positive weights, at least one positive heuristic). The package ships `py.typed` and is checked with mypy.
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

A runnable version that loads its rubric from [`examples/rubric.yaml`](examples/rubric.yaml) and uses a Bedrock judge is in [`examples/quickstart.py`](examples/quickstart.py):

```bash
cd examples && python quickstart.py   # needs AWS_BEARER_TOKEN_BEDROCK
```

Outside async code, call `metric.evaluate(RESPONSE)`. For RAGAS-style use, `await metric.ascore(response=RESPONSE)` returns a `MetricResult` whose `traces["output"]` holds the full breakdown.

### Examples

Everything in [`examples/`](examples/), in a suggested reading order:

| File | What it shows | Needs an LLM? |
|---|---|---|
| [`rubric.yaml`](examples/rubric.yaml) | A four-heuristic rubric with weights and one negative heuristic. All the other examples use it, except the use-case folders, which have their own. | No |
| [`scoring_walkthrough.ipynb`](examples/walkthroughs/scoring_walkthrough.ipynb) | How a claims x heuristics matrix becomes precision, recall and F-beta, rule by rule, with strict vs lenient, β and weighting comparisons. | No |
| [`positive_vs_negative_heuristics.ipynb`](examples/walkthroughs/positive_vs_negative_heuristics.ipynb) | How polarity changes scoring: positives drive recall and negatives only cost precision, repeated violations add up, a violation outweighs a positive match in the same claim, unused negatives are free, how much one violation costs at different weights, why an absence can't be a negative, and how β trades omissions against violations. | No |
| [`quickstart.py`](examples/quickstart.py) | The smallest end-to-end run: build a Bedrock judge, score one response, print each claim and the heuristics it matched. | Yes |
| [`rubric_eval_bedrock.ipynb`](examples/bedrock/rubric_eval_bedrock.ipynb) | A batch evaluation using a Bedrock judge, with a score table, a drill-down into one response, a rubric health check, and a step-by-step replay of extraction and verification. | Yes |
| [`cost_share/`](examples/cost_share/) | A worked use case: patient cost-share quotes scored against an eight-heuristic benefits rubric, with a checklist view and a heuristic-by-heuristic comparison of the judge's verdicts against a reviewer's. Its [README](examples/cost_share/README.md) explains the domain, every heuristic and the known weak spots. | Yes |
| [`instruction_following/co_detector_replacement/`](examples/instruction_following/co_detector_replacement/) | An instruction-following use case: job summaries for replacing an apartment CO detector, scored against a master electrician's eight-heuristic procedure rubric (six required steps, two forbidden actions) and compared with the electrician's verdicts. Its [README](examples/instruction_following/co_detector_replacement/README.md) explains the procedure, every heuristic and the known weak spots. | Yes |
| [`heuristic_examples_ab_bedrock.ipynb`](examples/bedrock/heuristic_examples_ab_bedrock.ipynb) | An A/B test of `heuristic_examples`: every case scored repeatedly with examples off and on, comparing scores against run-to-run noise, per-heuristic coverage and claims side by side, plus a check that example wording doesn't leak into claims. | Yes |

Notebooks live in subfolders, so `examples/` itself only holds the shared `rubric.yaml` and `quickstart.py`: [`walkthroughs/`](examples/walkthroughs/) needs no LLM, [`bedrock/`](examples/bedrock/) needs a Bedrock judge, and each use case has its own folder. Run a notebook from inside its own folder so its relative paths resolve. `uv sync` installs `ipykernel`, so you can pick the project's `.venv` as the kernel.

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

For a client `llm_factory` does not support, subclass `InstructorBaseRagasLLM` and implement both methods. Another route is to wrap a LiteLLM client with Instructor. [`examples/quickstart.py`](examples/quickstart.py) does this for AWS Bedrock (`build_llm()`), and sections 1–2 of [`examples/bedrock/rubric_eval_bedrock.ipynb`](examples/bedrock/rubric_eval_bedrock.ipynb) explain each setting.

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
| `heuristic_examples` | `bool` | `False` | Add each heuristic's `example` to the extraction prompt as a one-shot example. See [One-shot extraction examples](#one-shot-extraction-examples). Requires at least one heuristic with an `example`. |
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
| `example` | `str \| None` | `None` | One claim-sized sentence that exhibits the property. Used only when `Effishint(heuristic_examples=True)`. |

### `Rubric`

| Field | Type | Default | Description |
|---|---|---|---|
| `heuristics` | `list[Heuristic]` | required | At least one heuristic, with unique ids and at least one `positive`. |
| `weighting` | `"explicit" \| "uniform" \| "priority" \| Callable[[Heuristic], float]` | `"explicit"` | How weights are assigned. A callable must return a finite value > 0. |

Loaders: `Rubric.from_dict`, `Rubric.from_list`, `Rubric.from_json`, `Rubric.from_yaml` (requires the `yaml` extra). See [`examples/rubric.yaml`](examples/rubric.yaml) for the file format. Section 9 of [`examples/walkthroughs/scoring_walkthrough.ipynb`](examples/walkthroughs/scoring_walkthrough.ipynb) compares the `explicit`, `uniform` and custom weighting schemes on the same response.

### How the score is computed

Weights are normalised so the positive heuristics have a mean of 1, so `[2, 1, 1]` and `[0.5, 0.25, 0.25]` produce the same score. Negative heuristics are left out of that mean, so adding one never changes the score of a response that doesn't trigger it.

| Quantity | Definition |
|---|---|
| Recall | `sum(w_j * covered_j) / sum(w_j)` over positive heuristics, where `covered_j` means at least one claim satisfies heuristic `j`. |
| Precision | `TP / (TP + FP)` over claims. A claim matching any negative heuristic is a false positive weighted by the largest matching negative weight, even if it also matches a positive one. Otherwise a claim matching a positive heuristic is a true positive weighted by the largest matching weight. An unmatched claim is a false positive of weight 1.0 in `strict` mode and ignored in `lenient` mode. |
| F-beta | `(1 + b^2) * P * R / (b^2 * P + R)`, or `0` when both are `0`. A response with no extracted claims scores `0`. |

[`examples/walkthroughs/scoring_walkthrough.ipynb`](examples/walkthroughs/scoring_walkthrough.ipynb) works through each rule by hand: weights in section 1, recall in section 3, precision in section 4, strict vs lenient in section 6, and choosing β in section 8.

### Writing heuristics

Heuristics must be verifiable on a single claim. Whole-response properties are not supported.

| Supported (claim-level) | Not supported (holistic) |
|---|---|
| "The claim cites a specific source." | "The response is under 200 words." |
| "The claim expresses uncertainty." | "The response uses bullet points." |
| "The claim recommends consulting a professional." | "The response has a friendly tone." |

A heuristic that appears in `result.uncovered` across many responses is often holistic or poorly worded.

### One-shot extraction examples

Claim extraction doesn't see the rubric. That keeps claims neutral and reusable, but RAGAS decomposition is tuned for factual claims and can strip the wording a heuristic looks for:

| Response says | Extracted claim might be | Heuristic that then fails |
|---|---|---|
| "A 2015 Cochrane review found ibuprofen effective." | "Ibuprofen is effective." | `cites_source` |
| "Its effect can vary between people." | "Ibuprofen's effect varies." | `expresses_uncertainty` |

Give a heuristic an `example` and set `heuristic_examples=True`. Each example becomes a one-shot pair in the extraction prompt, added after the RAGAS examples: the sentence as input, kept verbatim as a single claim. This shows the extractor, by demonstration, that this kind of wording belongs inside a claim.

```yaml
- id: cites_source
  description: The claim attributes its information to a specific, named source.
  example: According to a 2019 CDC report, flu vaccination cut hospitalisations by 40%.
```

```python
metric = Effishint(llm=llm, rubric=rubric, heuristic_examples=True)
```

Guidelines:

- **One claim per example.** The example is kept verbatim as one claim, so a compound sentence teaches the extractor not to split.
- **Use a different topic from the responses you'll score.** An example that closely resembles your test responses can push the extractor to reproduce its phrasing.
- **Negative heuristics benefit too.** An example such as "Adults can take 500 mg of paracetamol every 4 hours." keeps dosing details from being dropped, so violations stay detectable.
- **Extraction only.** Examples never reach the verification prompt. Each example adds a few lines to the single extraction call.

To measure whether examples help with your judge model and responses, run [`examples/bedrock/heuristic_examples_ab_bedrock.ipynb`](examples/bedrock/heuristic_examples_ab_bedrock.ipynb). It scores each case with examples off and on and reports the difference against run-to-run noise.

Raising `coverage` to `"high"` also reduces stripping, and the two can be combined. Section 9 of [`examples/bedrock/rubric_eval_bedrock.ipynb`](examples/bedrock/rubric_eval_bedrock.ipynb) prints the extracted claims next to the response, so you can check what survived.

## Roadmap

- **Validate against human annotators.** Measure how closely effishint scores track human ratings of the same responses, for example by rank correlation, and publish the results.
- **Incremental rubric changes.** Add or reword a heuristic and re-verify only that column of a stored result, without re-extracting claims.

## Development

The project is managed with [uv](https://docs.astral.sh/uv/). Dev tools live in the `dev` dependency group, and `uv.lock` pins exact versions.

```bash
make install        # uv sync + pre-commit install: .venv, package, dev group, git hooks
make secrets        # run the secret scan and notebook output stripping on every file
make diagrams       # render docs/diagrams/*.mmd to SVG (needs Docker)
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

`make install` also installs [pre-commit](https://pre-commit.com/) git hooks (see `.pre-commit-config.yaml`): [gitleaks](https://github.com/gitleaks/gitleaks) blocks commits containing API keys, tokens or passwords, and [nbstripout](https://github.com/kynan/nbstripout) strips notebook outputs so printed credentials can't be committed. `examples/walkthroughs/scoring_walkthrough.ipynb` keeps its outputs, since it makes no LLM calls. Run `make secrets` to check every file.

Diagrams used in the notebooks live in `docs/diagrams/` as Mermaid sources (`.mmd`) with rendered SVGs beside them, because GitHub's notebook preview and VS Code don't render Mermaid in notebooks. After editing a `.mmd` file, run `make diagrams` and commit both files. The README uses Mermaid directly, since GitHub renders it there.

Formatting uses black and linting uses ruff, both at a line length of 100. Configuration lives in `pyproject.toml`. The pipeline tests use a fake LLM that exercises the real RAGAS prompt classes, so no API key is needed to run the suite.

## Philosophy

Magikarp spends a long time splashing before it evolves, and effishint is built the same way: small, cheap, inspectable evaluation steps you can run constantly without thinking about cost. Steady low-overhead iterations on a rubric compound into evaluations you can trust at scale.

## License

Released under the MIT License.
