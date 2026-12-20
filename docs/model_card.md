# Model card: ids (network intrusion detector), version 2

Owner: Gilmor. Registered: 2026-12-20. Code: commit 8d92c5d. MLflow run: c4de827d1c0d4bf6a7568507c25a1c8d.
Version 1 (run eeee744acdea4556a0b76e242ccbde82) is the same model from an earlier commit, kept for rollback.

## Intended use

Scores each network flow and raises an alert when its score is at or above 0.928. Alerts go to tier-1 SOC
analysts, who decide whether to escalate, block or dismiss: a person always decides. The threshold is set so
that about 30 benign flows an hour become alerts, the analysts' capacity (0.0514 % of benign flows).

It is a second line next to signature rules, not the only detector: it misses most attack types it was not
trained on (see Limitations).

Must not be used for: blocking traffic automatically; judging or monitoring individual employees; networks
unlike the CIC-IDS2017 testbed without a new evaluation.

## Data

CIC-IDS2017, five days of captured traffic. Trained on Monday to Wednesday (benign traffic, FTP-Patator,
SSH-Patator, five DoS types, Heartbleed). Sampled: 20 % of benign flows, every attack flow up to 20,000 per type,
with weights so rates are not distorted. Fitted on 195,873 flows; 140,748 benign flows set the threshold.

Frozen holdout: Thursday and Friday (5 files, 217,836 flows, 7 attack types, none of them in training).
Each file's SHA-256 is in config/config.yaml; the gate refuses to run if any changes.

Known problems in the data: duplicate flows, infinite rates (cleaned to missing), capture features that identify
the testbed (Destination Port, Init_Win_bytes; excluded and checked), web attacks without payload.
No IP addresses, source ports or timestamps are read.

## Metrics (frozen holdout, 95 % bootstrap intervals)

| Metric | Value | 95 % interval | Baseline |
| --- | --- | --- | --- |
| Macro recall at the alert budget (the gate metric) | 0.083 | 0.075 to 0.097 | 0.0005 (random scorer) |
| Macro ROC-AUC | 0.857 | 0.852 to 0.861 | 0.5 |
| Same model, seed 42 (run 92fecb75): macro recall | 0.035 | 0.028 to 0.049 | failed the gate |
| Random split, for comparison (run 3633b5d0): macro recall | 0.676 | 0.654 to 0.699 | misleading |

Per attack type, recall at the budget: DDoS 0.530, Web Attack Sql Injection 0.048, XSS 0.003, PortScan 0.001,
Bot 0.000, Infiltration 0.000, Web Attack Brute Force 0.000.

Gate: macro recall at least 0.075, a no-regression floor (docs/decisions/0001-gate-metric.md). The business
target of 0.30 is not met.

## Limitations

- Catches almost none of the attack types it has not seen: only DDoS is caught at all.
- The result depends on the seed: macro recall 0.083 with seed 3217, 0.035 with seed 42, with the same ROC-AUC.
- A random split overstates quality (0.676 against 0.083): never quote it as the model's performance.
- When it misses, it misses silently: the alert rate stays at benign level, so nobody sees the failure without labels.

## Monitoring

Weekly, per period, against the training days (docs/drift.png, MLflow experiment ids-monitoring):
- Alert when PSI on any of the three most important features (Flow IAT Min, Fwd IAT Min, Flow IAT Mean) exceeds
  0.25 (the training days never exceeded 0.131), or when alerts exceed 1.0 per 1,000 flows (benign-only Monday: 0.39).
- Known blind spot: Web attacks and Bot changed neither PSI nor the alert rate while recall was zero. Only
  labelled incidents show such failures, so analysts' confirmed incidents are reviewed every week.
- Retrain when analysts confirm an attack type not in the training data, or when recall on labelled incidents
  in a period falls below 0.075. Not on PSI alone: PSI was highest where the model failed (PortScan) and also
  fired where it worked (DDoS). A retrained model must pass the gate before it is registered.

## Rollback

The API serves ids@champion. To roll back: make champion V=1 (moves the alias and restarts the API, no
rebuild), then check that curl localhost:8888/ready names ids/1. Every stored score records the version
that made it.

Who may move champion: the model owner, only after the gate passed and this card was reviewed. The engineer
on call may roll back to the previous version at once, and records why in the incident log.
