import logging
import os
import time
from pathlib import Path

import joblib
from dotenv import load_dotenv

from ids.config import load_config
from ids.data import load_all
from ids.features import prepare
from ids.model import at_budget, auroc_by_label, fit_lgb

logger = logging.getLogger(__name__)


def main():
    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    model_path = os.environ.get("MODEL_PATH", cfg["model_path"])
    t0 = time.time()

    flows, flow_index, quality = load_all(cfg)
    d = prepare(flows, flow_index, quality, cfg)
    X, y, label = d["X"], d["y"], d["label"]
    logger.info("fit %d flows (%d attacks) · calibration %d · test %d (%d attacks)",
                d["fit"].sum(), y[d["fit"]].sum(), d["calib"].sum(), d["test_d"].sum(), y[d["test_d"]].sum())
    logger.info("false-positive budget %.4f%%", d["fpr_budget"] * 100)

    t1 = time.time()
    model = fit_lgb(X, y, d["fit"], d["features"], cfg["seed"])
    score = model.predict_proba(X[d["features"]])[:, 1]
    train_seconds = time.time() - t1

    thr, alert, fpr, recall = at_budget(score, d["calib"], d["test_d"], y, label, d["fpr_budget"])
    auc = auroc_by_label(score, d["test_d"], y, label, d["unseen"])
    logger.info("threshold %.3f · realised FPR %.4f%%", thr, fpr * 100)
    logger.info("macro recall %.3f · DDoS recall %.3f · macro ROC-AUC %.3f",
                recall.mean(), recall["DDoS"], auc.mean())
    logger.info("training and scoring %.0fs · whole run %.0fs", train_seconds, time.time() - t0)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": thr, "features": d["features"]}, model_path)
    logger.info("Model saved in %s", model_path)


if __name__ == "__main__":
    main()
