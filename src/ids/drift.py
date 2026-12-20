"""Monitoring plan (Sessions 4 to 6): input drift and the model's metric, period by period, on one time axis.

Periods are the eight capture segments, Monday to Friday afternoon. The reference is the training days.
  ids-drift      writes docs/drift.png and docs/drift.csv, and records them in MLflow
"""
import logging
import os
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from ids.config import load_config
from ids.data import FILES, load_all
from ids.features import clean_input
from ids.registry import load_bundle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)
PSI_WATCH, PSI_ALERT = 0.10, 0.25   # the usual rule of thumb: under 0.1 stable, over 0.25 a real shift


def psi(ref, ref_w, cur, cur_w, bins=10, eps=1e-4):
    """Population stability index of one feature: weighted, with bins at the reference's deciles."""
    ref, cur = np.nan_to_num(ref, nan=-1.0), np.nan_to_num(cur, nan=-1.0)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges, weights=ref_w)[0] / ref_w.sum() + eps
    q = np.histogram(cur, edges, weights=cur_w)[0] / cur_w.sum() + eps
    return float(np.sum((q - p) * np.log(q / p)))


def main():
    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    # The model in production: the champion, or MODEL_URI=models/ids.joblib to use a local file.
    uri = os.environ.get("MODEL_URI", f"models:/{cfg['mlflow']['model_name']}@champion")
    bundle, served = load_bundle(uri, cfg)
    logger.info("Monitoring %s", served)
    model, features, thr = bundle["model"], bundle["features"], bundle["threshold"]
    flows, _, _ = load_all(cfg)
    X = clean_input(flows[features]).astype("float64")
    score = model.predict_proba(X)[:, 1]
    alert = score >= thr
    w = flows["weight"].to_numpy(dtype="float64")
    attack = (flows["label"] != "BENIGN").to_numpy()
    train = flows["day"].isin(cfg["train_days"]).to_numpy()

    top = [f for _, f in sorted(zip(model.feature_importances_, features), reverse=True)[:3]]
    rows = []
    for k, (_, day, seg) in enumerate(FILES):
        m = (flows["seg"] == k).to_numpy()
        row = {"period": seg, "day": day, "training": day in cfg["train_days"]}
        for f in top:
            row[f"psi_{f}"] = psi(X.loc[train, f].to_numpy(), w[train], X.loc[m, f].to_numpy(), w[m])
        row["alerts_per_1000_flows"] = 1000 * float(np.sum(w[m] * alert[m]) / np.sum(w[m]))
        row["recall"] = float(alert[m & attack].mean()) if (m & attack).any() else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    Path("docs").mkdir(exist_ok=True)
    table.to_csv("docs/drift.csv", index=False)
    print(table.round(3).to_string(index=False))

    x = np.arange(len(table))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    for ax in (ax1, ax2):
        ax.axvspan(-0.5, table["training"].sum() - 0.5, color="0.92")
    for f in top:
        ax1.plot(x, table[f"psi_{f}"], marker="o", label=f)
    ax1.axhline(PSI_WATCH, color="0.5", ls=":", lw=1)
    ax1.axhline(PSI_ALERT, color="tab:red", ls="--", lw=1, label=f"alert threshold {PSI_ALERT}")
    ax1.set_ylabel("PSI vs training days")
    ax1.set_title("Input drift and model metric per capture period (grey = training days)")
    ax1.legend(fontsize=8)
    ax2.bar(x, table["recall"].fillna(0), color="tab:blue", alpha=0.6, label="recall at budget (needs labels)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("recall")
    ax3 = ax2.twinx()
    ax3.plot(x, table["alerts_per_1000_flows"], color="tab:orange", marker="s", label="alerts per 1,000 flows (no labels)")
    ax3.set_ylabel("alerts per 1,000 flows")
    ax2.set_xticks(x, table["period"])
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("docs/drift.png", dpi=150)
    logger.info("Wrote docs/drift.png and docs/drift.csv")

    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    if uri.lower() != "none":
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg["mlflow"]["experiment"] + "-monitoring")
        with mlflow.start_run(run_name="drift") as run:
            mlflow.log_params({"model": served, "psi_alert": PSI_ALERT, "top_features": ",".join(top), "threshold": thr})
            for k, r in table.iterrows():
                keep = [c for c in table.columns if c.startswith("psi_") or c in ("alerts_per_1000_flows", "recall")]
                mlflow.log_metrics({c: float(r[c]) for c in keep if not pd.isna(r[c])}, step=int(k))
            mlflow.log_artifact("docs/drift.png")
            mlflow.log_artifact("docs/drift.csv")
            logger.info("Drift run %s recorded in MLflow", run.info.run_id)


if __name__ == "__main__":
    main()
