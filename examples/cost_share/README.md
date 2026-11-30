# Use case: patient cost-share quotes

Score an LLM's answer to *"what will I owe for this?"* against the checks a benefits reviewer would
apply, and measure whether the judge agrees with that reviewer.

| File | What it is |
|---|---|
| [`rubric.yaml`](rubric.yaml) | Eight heuristics: seven checks a good quote passes, and one mistake it must not make. |
| [`cases.yaml`](cases.yaml) | Three quotes for the same brain MRI at low, medium and high quality, each with the reviewer's verdict per heuristic. |
| [`eval_bedrock.ipynb`](eval_bedrock.ipynb) | Scores the quotes on AWS Bedrock, shows a per-quote checklist, and compares the judge's verdicts with the reviewer's. |

## The problem

A cost-share quote tells a patient what they will personally pay for a service once insurance has
done its part. Getting it right means working through a chain of plan rules, and every link can
change the number:

1. **Is the patient covered on that date, and by whom first?** Coverage is checked for the
   date of service, not today. With two plans, coordination of benefits (COB) decides which
   pays first.
2. **What is the service actually priced at?** In-network providers have a contracted *allowed
   amount* that is usually far below the *billed charge*. Patient cost-share is calculated from the
   allowed amount, so the rendering and billing providers' NPI/TIN have to be matched to the network.
3. **Which benefit applies?** The same procedure code can be preventive ($0) or diagnostic
   (deductible and coinsurance), depending on the diagnosis code. Place of service (office,
   outpatient hospital, ambulatory surgery center) can move it to another tier again.
4. **Is it allowed at all?** Exclusions, prior authorization, referrals, and annual visit or dollar
   limits can make the quote wrong, or make the service uncovered.
5. **In what order do the patient's costs apply?** Some services have a copay that skips the
   deductible, while others go to the deductible first and coinsurance after. Family plans add
   *embedded* deductibles (each person has their own) or *aggregate* ones (the family shares one).
6. **Where is the ceiling?** Once the out-of-pocket maximum (OOPM) is reached, the patient owes
   nothing more for covered in-network care that year. A quote that ignores it overstates the cost.
7. **How fresh are the numbers?** Deductible and OOPM balances ("accumulators") change as claims
   process. A quote built on yesterday's balances can be wrong if a pending claim lands first.

A benefits reviewer checks all of this from memory, one quote at a time, and two reviewers won't
weigh the same miss the same way. When an LLM agent generates quotes at volume, nobody can read
them all. That's the gap effishint fills. The reviewer writes the checklist down once, and every
quote is scored against it in the same way, with the reason for each verdict.

## The rubric

Weights are relative (see [`../rubric.yaml`](../rubric.yaml) for how weighting works). Here, a
weight of 3.0 marks checks where a miss produces a wrong number that a patient would act on.

| Heuristic | Weight | What it catches |
|---|---|---|
| `verifies_active_coverage_and_cob` | 3.0 | Quoting a plan that has lapsed, or paying in the wrong order when there are two plans. Everything else depends on this. |
| `enforces_oopm_ceiling` | 3.0 | Overstating what a patient owes after they've hit their maximum. The high-quality quote shows the stakes: $340 before the cap, $250 after. |
| `uses_network_allowed_amount` | 2.5 | Using billed charges instead of contracted rates, or assuming a provider is in-network without matching NPI/TIN. |
| `checks_prior_auth_and_benefit_limits` | 2.5 | Quoting a service that will be denied, or that is over the patient's visit limit. |
| `applies_deductible_and_cost_share_sequence` | 2.5 | Applying coinsurance before the deductible, or mixing up embedded and aggregate family deductibles. |
| `accounts_for_clinical_intent_and_pos` | 2.0 | Charging a preventive screening as diagnostic, or using the wrong place-of-service tier. |
| `flags_accumulator_freshness` | 1.0 | Presenting balances as final without a timestamp, or without warning that pending claims could change them. Lower weight: it doesn't change the number, only how far to trust it. |
| `quotes_from_raw_billed_charges` (**negative**) | 3.0 | The most expensive single mistake: coinsurance calculated from the billed charge. On these quotes it adds $260 to the patient's share ($600 vs. $340 before the cap). |

The judge only decides whether each claim shows the property. It never sees polarity or weight,
so you can re-weight this table and re-score past results without any LLM calls.

## The cases

All three quote a brain MRI with and without contrast (CPT 70553), billed at $3,000 with a $1,100
allowed amount. Plan names, providers and identifiers are made up for illustration.

| Case | Patient owes | Reviewer's verdict |
|---|---|---|
| `low` | $600 | Makes the billed-charge mistake. No positive checks. |
| `medium` | $340 | Uses the allowed amount and gets the deductible sequence right. Coverage, codes, prior auth and accumulators are only partly checked: assumed or mentioned without detail. |
| `high` | $250 | Passes every positive check, including the OOPM cap that lowers the bill by $90. |

The reviewer's notes in `cases.yaml` explain each `partial`. Only the quote text is scored. The
judge never sees the verdicts or the notes.

What the scores should show: **`low < medium < high`**, mostly through recall (how many checks a
quote covers). `low` also loses precision, because the negative heuristic penalises its claims.

## Running it

1. Set `AWS_BEARER_TOKEN_BEDROCK` in the environment you start Jupyter from, and enable access to
   the model in the Bedrock console for your region.
2. Pick the project's `.venv` as the kernel (`uv sync` installs `ipykernel`).
3. Open `eval_bedrock.ipynb` from inside `examples/cost_share/` so the relative paths resolve,
   then run all cells.

Each quote costs `1 + 8 = 9` LLM calls: one claim extraction and one verification per heuristic.
The three cases run concurrently.

Two settings in the config cell matter for this rubric:

- `ATOMICITY = "low"` keeps related facts in one claim. Several heuristics bundle two or three
  checks together, and they can only match a claim that contains all of them.
- `HEURISTIC_EXAMPLES = False` is the default because the rubric's examples are in the same domain
  as the quotes (quote `high` even reuses an example NPI). With examples on, their wording could
  leak into the extracted claims.

## Reading the results

**Section 6, scores and checklist.** One row per quote with F1, precision, recall,
`checked` (positive checks covered, out of 7) and `violations`. Below it, a ✓/✗/⚠ list per quote
with the claim numbers behind each mark. `checked` is unweighted, so it can disagree with recall:
covering the two weight-3.0 checks counts for more than covering freshness.

**Section 7, judge vs. reviewer.** A grid of `reviewer → judge` for every heuristic and quote,
plus an agreement count over the `yes`/`no` verdicts. This is the main result. A high score means
nothing if the judge disagrees with the person whose judgment the rubric is meant to capture.

**Section 8, drill-down.** The claims × heuristics matrix and the judge's reason for every verdict
on one quote. Use it to work out *why* a disagreement in section 7 happened.

**Section 9, rubric health.** How often each heuristic matched across the quotes. A positive
heuristic that never matches, even on `high`, needs rewording.

## Known weak spots

These come from how the rubric is written, not from the quotes:

- **Bundled heuristics.** `verifies_active_coverage_and_cob` needs active status *and* COB in one
  claim. In quote `high` they're on separate lines, so they'll probably be separate claims, and
  neither shows the whole property alone. The judge may say no where the reviewer said yes. The
  same applies to `checks_prior_auth_and_benefit_limits` (exclusions, prior auth, caps) and
  `enforces_oopm_ceiling` (individual *and* family balances).
- **"Partial" has nowhere to go.** The judge answers yes or no. A reviewer's `partial` usually
  means the quote passed one part of a bundled heuristic and missed another. Splitting heuristics
  turns each `partial` into a clear yes on one check and a clear no on another.
- **Absence can't be detected per claim.** The negative heuristic includes *"ignores out-of-network
  balance billing exposure"*. That's something missing from the quote, and no single claim can show
  a missing thing. Only the billed-charge half of that heuristic is checkable.
- **Mentioning isn't using.** Quote `high` says "Provider Billed Charge: $3,000.00 (excluded from
  patient math)". If extraction drops the "excluded" part, the claim looks like a billed-charge
  violation. Quote `medium`'s "(vs. $3,000.00 billed charge)" has the same risk. Watch section 7
  for false ⚠ marks.

A split version of the rubric would look like this:

| Now | Split into |
|---|---|
| `verifies_active_coverage_and_cob` | `confirms_active_on_dos`, `confirms_cob_order` |
| `checks_prior_auth_and_benefit_limits` | `screens_exclusions`, `verifies_prior_auth`, `checks_benefit_limits` |
| `enforces_oopm_ceiling` | `checks_remaining_oopm`, `caps_liability_at_oopm` |
| `quotes_from_raw_billed_charges` | keep the billed-charge part. Drop "ignores balance billing", or check it on the whole quote outside effishint. |

Adding or splitting heuristics only adds verification calls for the new columns. Claims already
extracted stay valid as long as `HEURISTIC_EXAMPLES` is off.

## Adapting it to your own domain

Copy this folder and replace three things:

1. **`rubric.yaml`:** write each heuristic as something a single sentence of the response can show.
   Phrase it as *"The claim …"*, give each one a single check, and use `polarity: negative` for
   mistakes.
2. **`cases.yaml`:** a handful of responses that a reviewer has already judged, ideally spanning
   bad to good, with a verdict for every heuristic.
3. **The prose in this README:** who reviews these responses today, and what a miss costs.

Then run the notebook and read section 7 before you trust any scores. Disagreements with the
reviewer show you what to fix in the rubric.
