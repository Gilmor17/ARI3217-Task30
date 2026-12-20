"""The scoring API (Session 6, Stage 15): the image holds code only; the model comes from the registry."""
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from ids.config import load_config
from ids.db import save_score
from ids.features import clean_input
from ids.metrics import ALERTS, INPUTS, LATENCY, PREDICTIONS
from ids.registry import load_bundle

load_dotenv()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

config = load_config()
APP_VERSION = os.environ.get("APP_VERSION", "dev")
# Which model to serve: the registry alias by default, or a local file for working offline.
MODEL_URI = os.environ.get("MODEL_URI", f"models:/{config['mlflow']['model_name']}@champion")
state = {"bundle": None, "model_version": None}


def load_until_ready(uri, wait=5):
    """Runs in the background, so /health answers at once. Keeps trying until the registry answers."""
    while state["bundle"] is None:
        try:
            state["bundle"], state["model_version"] = load_bundle(uri, config)
            logger.info("Serving %s (from %s), threshold %.3f, app version %s",
                        state["model_version"], uri, state["bundle"]["threshold"], APP_VERSION)
        except Exception as err:
            logger.warning("No model loaded yet, retrying in %d s: %s", wait, err)
            time.sleep(wait)


@asynccontextmanager
async def lifespan(app):
    # Alive at once; ready only when a model is loaded. Until then /ready and /score answer 503.
    threading.Thread(target=load_until_ready, args=(MODEL_URI,), daemon=True).start()
    yield


app = FastAPI(title="Intrusion detector", lifespan=lifespan)


class Flow(BaseModel):
    features: dict[str, float | None]


@app.get("/health")
def health():
    """Liveness: is the process running?"""
    return {"status": "ok"}


@app.get("/ready")
def ready(response: Response):
    """Readiness: can it do useful work? Only once a model is loaded."""
    if state["bundle"] is None:
        response.status_code = 503
        return {"ready": False, "model_version": None}
    return {"ready": True, "model_version": state["model_version"], "app_version": APP_VERSION}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/score")
def score(flow: Flow):
    bundle = state["bundle"]
    if bundle is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    features, threshold = bundle["features"], bundle["threshold"]
    missing = [f for f in features if f not in flow.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    duration = flow.features.get("Flow Duration")
    with LATENCY.time():
        df = clean_input(pd.DataFrame([flow.features])[features].astype("float64"))
        p = float(bundle["model"].predict_proba(df)[0][1])
        alert = p >= threshold
        save_score(duration, p, bool(alert), state["model_version"])
    PREDICTIONS.inc()
    if alert:
        ALERTS.inc()
    if duration is not None and duration >= 0:
        INPUTS.observe(duration / 1e6)
    return {"score": round(p, 4), "alert": bool(alert), "threshold": round(threshold, 4),
            "model_version": state["model_version"]}
