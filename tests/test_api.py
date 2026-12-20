"""The API, checked with a local model file instead of the registry, so make ci needs no server."""
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"Flow Duration": rng.exponential(1e6, 400), "Flow Bytes/s": rng.exponential(1e4, 400)})
    y = (X["Flow Duration"] > 1e6).astype(int)
    model = lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(X, y)
    path = tmp_path_factory.mktemp("m") / "ids.joblib"
    joblib.dump({"model": model, "threshold": 0.5, "features": list(X.columns)}, path)
    monkeypatch_module.setenv("MODEL_URI", str(path))
    monkeypatch_module.delenv("DATABASE_URL", raising=False)
    from ids import api
    with TestClient(api.app) as c:
        for _ in range(50):
            if c.get("/ready").status_code == 200:
                break
            time.sleep(0.1)
        yield c


def test_ready_reports_the_model(client):
    body = client.get("/ready").json()
    assert body["ready"] is True and body["model_version"].startswith("file:")


def test_score_answers_with_a_probability(client):
    body = client.post("/score", json={"features": {"Flow Duration": 2e6, "Flow Bytes/s": None}}).json()
    assert 0.0 <= body["score"] <= 1.0 and isinstance(body["alert"], bool)


def test_missing_feature_is_rejected(client):
    assert client.post("/score", json={"features": {"Flow Duration": 1.0}}).status_code == 422
