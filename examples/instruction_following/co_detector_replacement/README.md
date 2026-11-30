# Use case: apartment CO detector replacement (instruction following)

Score an LLM's description of how a carbon monoxide (CO) detector in an apartment was replaced (or
should be) against the procedure a master electrician would follow. Then measure whether the judge
agrees with that electrician.

| File | What it is |
|---|---|
| [`rubric.yaml`](rubric.yaml) | Eight heuristics: six steps a correct job includes, and two mistakes that can disable alarms. |
| [`cases.yaml`](cases.yaml) | Three summaries of the same job at low, medium and high quality, each with the electrician's verdict per heuristic. |
| [`eval_bedrock.ipynb`](eval_bedrock.ipynb) | Scores the summaries on AWS Bedrock, shows a per-summary checklist, and compares the judge's verdicts with the electrician's. |

> **This is an evaluation example, not installation guidance.** The rubric and summaries are here
> to show how to score procedural text. Real work on building life-safety systems follows the
> manufacturer's instructions, local code and the authority having jurisdiction, and is done by
> qualified people.

## Why this is instruction following

Most rubrics ask whether a response says good things. This one asks whether it **follows a
procedure**, one with steps that must not be skipped and a few actions that must never happen.
That changes how to read the scores:

- **Recall is the headline.** A summary that skips de-energising the circuit has failed, however
  well written the rest is. Recall measures how many required steps are present.
- **Negative heuristics are the hard failures.** They describe actions that make the job worse than
  not doing it at all.
- **Precision matters less than usual.** Job summaries often include harmless detail ("logged the
  date on the maintenance sheet") that matches no heuristic. Strict mode counts that against
  precision. If that feels wrong for your procedure, try `mode="lenient"` or `beta=2` and re-score.
  Neither needs new LLM calls.

The same structure fits any procedure with required steps and forbidden actions: a safety
checklist, a runbook, a clinical protocol, a support escalation path.

## The problem

Replacing a CO detector in a multifamily building is more than swapping a unit on the ceiling. The
device is part of a system, and the system is easy to break without noticing:

1. **What kind of device is it?** It might be a standalone battery unit, a 120V AC hardwired alarm
   with battery backup, or a low-voltage device wired to the building's central fire alarm panel.
   Each needs a different procedure, so this has to be settled before anything is touched.
2. **What is it talking to?** Hardwired alarms in a unit are usually interconnected by a third
   conductor (often red), so when one sounds they all sound. Interconnect signalling generally isn't
   compatible across manufacturers. A mismatched unit can stay silent when another alarm triggers,
   or set off nuisance alarms.
3. **Is the circuit dead?** Turning off the breaker isn't enough without locking it out and
   proving zero voltage with a tester.
4. **Is the replacement valid?** CO alarms are listed to UL 2034, and system-connected CO detectors
   to UL 2075. Units wear out (typically 7–10 years), so a replacement should be listed and recently
   manufactured.
5. **Is it in the right place?** Location rules come from NFPA 72 (which absorbed the CO
   requirements of NFPA 720 in its 2022 edition) and local amendments: outside each sleeping area,
   on every level, and away from dead-air spaces, bathrooms and HVAC registers.
6. **Does the whole system work afterwards?** Power LED, local horn, and every interconnected unit
   sounding together. Testing only the new unit misses the most likely failure.

Removing a device from the building's fire alarm system without putting the panel in test or
bypass mode raises a trouble signal at the panel. Depending on the building, it may also reach
the monitoring company. That's why it's a negative heuristic.

A master electrician checks all of this from experience, one job at a time. When an LLM writes work
instructions or job summaries at volume, nobody reads them all. effishint lets the electrician
write the checklist down once and apply it to every summary in the same way.

## The rubric

| Heuristic | Weight | What it catches |
|---|---|---|
| `identifies_power_and_system_type` | 3.0 | Starting work without knowing whether the device is battery, 120V hardwired or on the building's fire alarm system. Every later step depends on this. |
| `isolates_and_verifies_dead_circuit` | 3.0 | Working on a live circuit: no breaker, no lockout/tagout, or no voltage test. The main personal-safety check. |
| `verifies_interconnect_compatibility` | 2.5 | Installing a unit that can't talk to the other alarms in the loop. |
| `tests_local_and_interconnect_alarm` | 2.5 | Calling the job done after the new unit beeps, without checking that the interconnected units sound too. |
| `checks_device_lifespan_and_ul_listing` | 2.0 | Installing an unlisted, old or wrongly listed unit. |
| `validates_code_compliant_placement` | 2.0 | Mounting it somewhere the code doesn't allow, or where steam and airflow cause false alarms or delayed detection. |
| `mixes_incompatible_interconnect_brands` (**negative**) | 3.0 | Wiring a different brand onto the existing interconnect conductor. The alarms may look fine and still fail to sound together. |
| `touches_central_fire_panel_device_without_bypass` (**negative**) | 3.0 | Pulling a system device without bypassing the panel or telling building management, which raises a trouble signal at the panel. |

The judge only decides whether each claim shows the property. It never sees polarity or weight, so
you can re-weight this table and re-score past results without any LLM calls.

## The cases

All three describe replacing the hallway CO/smoke detector in Apartment 4B. Brands and models
appear because interconnect compatibility depends on them. The summaries are illustrative, not
records of real jobs.

| Case | Reviewer's verdict |
|---|---|
| `low` | Wires a generic "universal" unit into the existing interconnect (the brand-mixing violation). No power isolation, no system check, no placement check. Only the local beep is tested. |
| `medium` | Isolates power, uses a matching harness, checks the unit's age and placement. Only partly identifies the system type (no check for a central-panel tie-in) and the interconnect (other units not confirmed as Kidde). Tests only the new unit. |
| `high` | Every positive step is documented, and neither failure mode occurs. |

The reviewer's notes in `cases.yaml` explain each `partial`. Only the summary text is scored. The
judge never sees the verdicts or the notes.

What the scores should show: **`low < medium < high`**. `low` should also lose precision, because
the brand-mixing claim is a violation.

## Running it

1. Set `AWS_BEARER_TOKEN_BEDROCK` in the environment you start Jupyter from, and enable access to
   the model in the Bedrock console for your region.
2. Pick the project's `.venv` as the kernel (`uv sync` installs `ipykernel`).
3. Open `eval_bedrock.ipynb` from inside this folder so the relative paths resolve, then run all
   cells.

Each summary costs `1 + 8 = 9` LLM calls: one claim extraction and one verification per heuristic.
The three cases run concurrently.

Two settings in the config cell matter for this rubric:

- `ATOMICITY = "low"` keeps related steps in one claim. Several heuristics bundle two or three steps
  together, and they can only match a claim that contains all of them.
- `HEURISTIC_EXAMPLES = False` is the default because the rubric's examples use the same breakers,
  brands and wire colours as the summaries. With examples on, their wording could leak into the
  extracted claims.

## Reading the results

**Section 6, scores and checklist.** One row per summary with F1, precision, recall, `checked`
(positive steps covered, out of 6) and `violations` (out of 2). Below it, a ✓/✗/⚠ list per summary
with the claim numbers behind each mark. For a procedure, `checked` is often the number people
want: "5 of 6 steps documented".

**Section 7, judge vs. electrician.** A grid of `reviewer → judge` for every heuristic and summary,
plus an agreement count over the `yes`/`no` verdicts. This is the main result.

**Section 8, drill-down.** The claims × heuristics matrix and the judge's reason for every verdict
on one summary.

**Section 9, rubric health.** How often each heuristic matched across the summaries. A positive
heuristic that never matches, even on `high`, needs rewording.

## Known weak spots

- **The reviewer may be more generous than the descriptions.** The electrician marks `medium` as
  passing placement, unit age/listing and circuit isolation. The summary says only "main hallway",
  "expired", "10-year battery" and a "voltage pen", with no lockout/tagout, no UL listing and no
  clearances. The descriptions ask for more, so the judge will probably say no to some of these.
  That's the useful kind of disagreement: decide whether the description or the verdict is wrong,
  and fix that one.
- **Bundled heuristics.** `isolates_and_verifies_dead_circuit` needs breaker off, lockout/tagout
  *and* a voltage test, and `tests_local_and_interconnect_alarm` needs the LED, the local horn *and*
  the interconnected units. If extraction splits them, no single claim shows the whole property.
- **Negations can look like violations.** Summary `high` says the unit is *not* a 24V panel device,
  "so no central station bypass was required". If extraction drops the "not", the claim looks like
  `touches_central_fire_panel_device_without_bypass`. Watch section 7 for false ⚠ marks.
- **Absence can't be detected per claim.** "*Without* placing the panel in bypass" is about a step
  that's missing. The judge can only flag it when a single claim shows the device being pulled with
  no bypass, or the panel raising a trouble signal.
- **"Universal" isn't a brand.** `low` wires a "universal" unit into the interconnect. Whether that
  counts as "a different brand" is something the description doesn't settle.

A split version of the rubric would look like this:

| Now | Split into |
|---|---|
| `isolates_and_verifies_dead_circuit` | `shuts_off_branch_breaker`, `applies_lockout_tagout`, `verifies_zero_voltage` |
| `tests_local_and_interconnect_alarm` | `confirms_ac_power_led`, `tests_local_horn`, `tests_interconnected_units` |
| `checks_device_lifespan_and_ul_listing` | `checks_ul_listing`, `checks_manufacture_date` |
| `mixes_incompatible_interconnect_brands` | reword to "a different or unverified brand", so a generic unit counts |

Adding or splitting heuristics only adds verification calls for the new columns. Claims already
extracted stay valid as long as `HEURISTIC_EXAMPLES` is off.

## Adapting it to another procedure

Copy this folder and replace three things:

1. **`rubric.yaml`:** one positive heuristic per required step, one negative heuristic per
   forbidden action. Phrase each so a single sentence of the response can show it, with one check
   per heuristic.
2. **`cases.yaml`:** a handful of responses an expert has already judged, ideally spanning unsafe to
   exemplary, with a verdict for every heuristic.
3. **The prose in this README:** who checks this procedure today, and what a skipped step costs.

Then run the notebook and read section 7 before you trust any scores.
