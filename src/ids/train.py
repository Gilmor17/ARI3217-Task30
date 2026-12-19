"""Train the detector and record the run in MLflow (Session 6, Stage 14).

  ids-train                       the given model, frozen holdout (Thu-Fri)
  ids-train --seed 42             the same model with another seed
  ids-train --split random        the misleading random split, kept on record for comparison
  ids-train --keep-capture        capture features left in: tracked to show the leak, never registered
MLFLOW_TRACKING_URI=none trains without recording anything.
"""
import argparse
import contextlib
import hashlib
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from ids.config import load_config
from ids.data import FILES, get_raw
from ids.evaluate import holdout_paths, intervals, run, save_bundle, sha256

logger = logging.getLogger(__name__)
LAST_RUN = "models/last_run_id"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state():
    """The commit, and whether tracked files differ from it (a dirty run cannot be rebuilt, so it is never registered)."""
    try:
        return git("rev-parse", "HEAD"), str(bool(git("status", "--porcelain", "--untracked-files=no"))).lower()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


def combined_sha(paths):
    """One fingerprint for a set of files: the SHA-256 of their sorted individual fingerprints."""
    return hashlib.sha256("".join(sorted(sha256(p) for p in paths)).encode()).hexdigest()


def metric_name(text):
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_").lower()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the detector and track the run in MLflow.")
    parser.add_argument("--seed", type=int, help="override the seed in config.yaml")
    parser.add_argument("--split", choices=["holdout", "random"], default="holdout")
    parser.add_argument("--keep-capture", action="store_true", help="leave the capture features in (diagnostic only)")
    args = parser.parse_args(argv)
    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    model_path = os.environ.get("MODEL_PATH", cfg["model_path"])

    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    if uri.lower() == "none":
        logger.warning("Tracking is off: this run is not recorded")
        run_context = contextlib.nullcontext()
    else:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        run_context = mlflow.start_run()

    try:
        with run_context as active:
            r = run(cfg, args.split, seed=args.seed, keep_capture=args.keep_capture)
            ci = intervals(r, cfg.get("gate_rounds", 1000))
            gate_metric, threshold = cfg["gate_metric"], cfg["gate_threshold"]
            value = r["metrics"][gate_metric]
            passed = args.split == "holdout" and not args.keep_capture and value >= threshold
            save_bundle(r, model_path)
            logger.info("%s split: %s %.3f (95 %% interval %.3f to %.3f), gate %s",
                        args.split, gate_metric, value, *ci[gate_metric], "passed" if passed else "not passed")
            if active is None:
                return

            raw = Path(os.environ.get("DATA_DIR", cfg["data_dir"])) / "raw" / "cicids2017"
            all_files = [get_raw(f, raw, cfg["kaggle_handle"]) for f, _, _ in FILES]
            mlflow.log_params({
                "seed": r["seed"], "split": args.split, "keep_capture": args.keep_capture,
                "train_days": ",".join(cfg["train_days"]), "test_days": ",".join(cfg["test_days"]),
                "benign_frac": cfg["benign_frac"], "attack_cap": cfg["attack_cap"], "calib_frac": cfg["calib_frac"],
                "analyst_capacity_per_hour": cfg["analyst_capacity_per_hour"], "n_features": len(r["features"]),
                "fit_rows": r["rows"]["fit"], "calib_rows": r["rows"]["calib"], "eval_rows": r["rows"]["eval"],
            })
            metrics = dict(r["metrics"], threshold=r["threshold"], fpr_budget=r["fpr_budget"])
            for m, (lo, hi) in ci.items():
                metrics[f"{m}_ci_low"], metrics[f"{m}_ci_high"] = float(lo), float(hi)
            metrics.update({f"recall_{metric_name(lab)}": float(v) for lab, v in r["recall"].items()})
            mlflow.log_metrics(metrics)
            commit, dirty = git_state()
            mlflow.set_tags({
                "git_commit": commit, "git_dirty": dirty,
                "data_sha256": combined_sha(all_files),
                "holdout_sha256": combined_sha(holdout_paths(cfg).values()),
                "gate_metric": gate_metric, "gate_threshold": threshold, "gate_passed": str(passed).lower(),
                "capture_features_included": str(args.keep_capture).lower(),
            })
            mlflow.log_artifact(model_path, artifact_path="bundle")   # model + threshold + feature list, as the API needs
            logged = mlflow.lightgbm.log_model(r["model"], name="model")
            mlflow.set_tag("model_uri", logged.model_uri)
            Path(LAST_RUN).write_text(active.info.run_id)
            logger.info("Run %s recorded in MLflow", active.info.run_id)
    except Exception:
        logger.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
