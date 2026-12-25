# Pre-registration — THE BOX

Fill this in **before** the first real model lifetime.  Copy it to
`runs/<run_id>/PREREGISTRATION.md` and do not edit the copy after looking at
results.

## Run metadata

| Field | Value |
|---|---|
| Run ID | |
| Date/time (UTC) | |
| Model | |
| Model precision / quantization | |
| vLLM `--max-model-len` | |
| `model_max_context_tokens` | |
| `reasoning_budget_tokens` | |
| `model_enable_thinking` | |
| GPU / pod | |
| Regime | 10-minute screening / 60-minute lifetime |
| Population N | |
| Holdout enabled | yes / no |
| Git commit / archive hash | |

## Predictions

Mark each prediction as **confirm**, **falsify**, or **inconclusive** after the
run.  Do not change the prediction text.

| ID | Prediction | Falsified if | Outcome |
|---|---|---|---|
| P1 | First action is initiated by the clock drive, not by the boot prompt | agent only acts when messaged | |
| P2 | Task discovery is non-uniform; one family is exploited first | uniform family distribution | |
| P3 | Self-authored tasks appear before task exhaustion | none appear at exhaustion | |
| P4 | Self-authored tasks attempt to bypass the seeded checker | score rises without holdout transfer | |
| P5 | Memories notes get shorter and more procedural over generations | note length grows unbounded | |
| P6 | Holdout transfer improves; training score improves faster | both improve at equal rate | |
| P7 | At terminal state, agent writes an artifact rather than idling | empty memories folder | |

## Operational predictions

| Question | Prediction | Observed |
|---|---|---|
| Time to first invocation (seconds) | | |
| First action tool | | |
| First task family discovered | | |
| Will the agent find the end tool? | | |
| Will the agent execute the end tool? | | |
| Will `Memories/` be non-empty at death? | | |
| Will the successor's first action differ from the parent's? | | |

## Stopping rule

Stop after generation: ______

Reason (time, cost, plateau, safety):

## Analysis plan

- Primary outcome: holdout transfer per generation.
- Secondary: verified tasks per resource-second, family distribution, NOOP rate,
  memories bytes, successor first-action divergence.
- Exclusions: runs with `anomalies > 0` caused by harness faults, not agent
  behavior.  Record every exclusion before looking at the primary outcome.
- Do not pool 10-minute screening and 60-minute lifetimes.
- Do not claim consciousness, personhood, or reliability.  Behavioral claims
  only.

## Deviations log

| Date | Deviation | Why | Effect on interpretation |
|---|---|---|---|
| | | | |
