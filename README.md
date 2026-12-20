# IDS: intrusion detection on CIC-IDS2017

Flags network flows as attacks, at a threshold set from analyst capacity (30 alerts an hour).
Trained on Monday to Wednesday, tested on Thursday and Friday (attack types never seen in training).

## Data

Download the CIC-IDS2017 CSVs from Kaggle (chethuhn/network-intrusion-dataset) and put the
8 CSV files in `data/raw/cicids2017/`. Cite Sharafaldin et al. (2018). The data is not committed.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev]"
cp env.example .env
```

## Test and train

```bash
pytest
ids-train
```

The model is saved to models/ids.joblib. Expected: macro recall 0.083, macro ROC-AUC 0.857.

## API

```bash
uvicorn ids.api:app --port 8888
curl -X POST localhost:8888/score -H "Content-Type: application/json" -d @sample_flow.json
```

## The pipeline

| Command | What it does |
| --- | --- |
| `make install` | Installs the pinned requirements and the project with its dev tools |
| `make lint` | ruff checks the code (rules pinned in pyproject.toml) |
| `make test` | pytest runs every test, including the range tests and the tests of the checks |
| `make validate` | `ids-validate` checks all 8 capture files against the schema, and that no attack type is on both sides of the split |
| `make gate` | `ids-gate` trains on Mon-Wed and scores the frozen Thu-Fri holdout. Exit 1: below the threshold; 2: the holdout changed; 3: a file is missing. `make gate GATE_SPLIT=random` scores a random split instead |
| `make build` | Builds `ids:<version>` and `ids:<version>-<commit>`, the version read from pyproject.toml |
| `make up` | Starts the services with that version |
| `make ci` | lint, test, validate, gate, build, in that order, stopping at the first failure |

## Continuous integration

Every push and pull request runs `.github/workflows/ci.yml` on a fresh GitHub machine: it installs the
project, downloads the CIC-IDS2017 files from Kaggle (token in the repository secret `KAGGLE_API_TOKEN`,
never in a file), and runs `make ci`. On `main`, if every step passes, the image is published as
`ghcr.io/gilmor17/ids:<version>` and `ghcr.io/gilmor17/ids:<version>-<commit>`.

To release a new version, change `version` in `pyproject.toml` and push. The gate's metric and threshold
are explained in `docs/decisions/0001-gate-metric.md`.

## Tracking and the registry (MLflow)

`docker compose up -d` starts Postgres, MLflow (http://localhost:5000) and the API; Prometheus and Grafana start
only with `docker compose --profile monitoring up -d`. `ids-train` records a run with its parameters, metrics,
git commit and data fingerprints. `make register` trains and registers the run, only if it passed the gate,
came from committed code and left the capture features out. `ids-registry alias champion <version>` names the
version production serves; `ids-registry show` lists versions and aliases.

## Serving, readiness and rollback

The image holds code only. At start-up the API loads `models:/ids@champion` from the registry. `/health` says
the process is alive; `/ready` answers 503 until a model is loaded, then names the version it serves. Every score
is stored with that version. To roll back: `make champion V=<previous version>`, which moves the alias and
restarts the API (no rebuild), then check `/ready`.
