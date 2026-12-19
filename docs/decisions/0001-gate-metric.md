# ADR 0001: Which number blocks a release of the intrusion detector

Status: accepted. Date: 2026-12-19. Decided by: Gilmor (model owner).

## Context

The detector scores network flows and alerts tier-1 SOC analysts, who can review about 30 alerts an hour.
That sets an alert budget of 0.0514 % of benign flows. The gate scores the model on the frozen holdout
(Thursday and Friday, 217,836 flows, 7 attack types, none of them seen in training).

## Options considered (frozen holdout, 95 % bootstrap intervals)

| Metric | Value | Interval | Baseline | Random split |
| --- | --- | --- | --- | --- |
| Macro recall at the alert budget | 0.083 | 0.075 to 0.097 | 0.0005 (random scorer at the budget) | 0.676 |
| Macro ROC-AUC | 0.857 | 0.852 to 0.861 | 0.5 (coin flip) | 0.994 |

Rejected: **ROC-AUC**. It measures the ranking at every cut-off, but the analysts only see the flows above one
cut-off. At 0.857 it looks acceptable while the model catches almost nothing at the budget (Bot 0.000,
Infiltration 0.000, PortScan 0.001). A gate on ROC-AUC would have shipped this model.

Rejected: **accuracy**. Most flows are benign, so a detector that never alerts is about 80 % accurate.

Chosen: **macro recall at the alert budget**. It answers the analysts' question (of each attack type, how much
do we catch with the alerts we can afford?) and weighs every attack type equally, so catching DDoS alone
cannot pass.

## The first threshold, and what happened

Before scoring, the threshold was set at 0.30: a detector that catches less than about a third of a typical
attack type adds little to signature rules. The model failed: 0.083 on the holdout. The failing CI run is the
ci check on commit 9e16840: https://github.com/Gilmor17/ARI3217-Task30/commit/9e16840
It passes easily on a random split (0.676), because there it is tested on attack types it was trained on.

Retraining on another window cannot fix this: the seven holdout attack types never occur on Monday to Wednesday.
The model was not tuned to pass.

## Decision

1. The business target stays at 0.30, and this model does not meet it. It must not be used as the only
   detector, and the model card says so.
2. The CI gate becomes a no-regression floor: 0.075, the lower end of the current model's 95 % interval.
   A new model below it is measurably worse than the current one and is blocked.
3. This threshold was set after the first gate failed. That is recorded here on purpose: it is a change of
   the gate's purpose (from "good enough" to "no worse"), not a number tried until it passed.

## Consequences

The pipeline can release improvements without pretending the model meets the target. The floor moves up
only by a new ADR, when a better model is registered. What would change this decision: a model whose
holdout interval lies above 0.30, or new labelled captures with the unseen attack types.
