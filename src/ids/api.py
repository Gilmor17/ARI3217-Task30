import logging
import os

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from ids.config import load_config
from ids.db import save_score
from ids.features import clean_input
from ids.metrics import ALERTS, INPUTS, LATENCY, PREDICTIONS

load_dotenv()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

config = load_config()
MODEL_PATH = os.environ.get("MODEL_PATH", config["model_path"])
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")
bundle = joblib.load(MODEL_PATH)
model, THRESHOLD, FEATURES = bundle["model"], bundle["threshold"], bundle["features"]
logger.info("Model %s loaded from %s (threshold %.3f)", MODEL_VERSION, MODEL_PATH, THRESHOLD)

app = FastAPI(title="Intrusion detector")


class Flow(BaseModel):
    features: dict[str, float | None]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/score")
def score(flow: Flow):
    missing = [f for f in FEATURES if f not in flow.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    duration = flow.features.get("Flow Duration")
    with LATENCY.time():
        df = clean_input(pd.DataFrame([flow.features])[FEATURES].astype("float64"))
        p = float(model.predict_proba(df)[0][1])
        alert = p >= THRESHOLD
        save_score(duration, p, bool(alert), MODEL_VERSION)
    PREDICTIONS.inc()
    if alert:
        ALERTS.inc()
    if duration is not None and duration >= 0:
        INPUTS.observe(duration / 1e6)
    return {"score": round(p, 4), "alert": bool(alert), "threshold": round(THRESHOLD, 4)}
