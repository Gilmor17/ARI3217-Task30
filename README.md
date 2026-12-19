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
