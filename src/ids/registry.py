"""Register runs and move aliases in the MLflow model registry (Session 6, Stage 14).

  ids-registry register           register the run ids-train just recorded (gate passed, committed code, no leak)
  ids-registry alias champion 2   point the champion alias at version 2
  ids-registry card 2 docs/model_card.md   attach the model card to version 2
  ids-registry show               list versions and aliases
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import joblib
import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient

from ids.config import load_config
from ids.train import LAST_RUN

logger = logging.getLogger(__name__)


def load_bundle(uri, cfg):
    """Load model, threshold and feature list from a registry alias (models:/ids@champion) or a local file.
    Returns the bundle and the name of what was loaded, such as ids/2."""
    if not uri.startswith("models:/"):
        return joblib.load(uri), f"file:{uri}"
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    name, alias = uri.removeprefix("models:/").split("@")
    version = MlflowClient().get_model_version_by_alias(name, alias)
    path = mlflow.artifacts.download_artifacts(run_id=version.run_id,
                                               artifact_path=f"bundle/{os.path.basename(cfg['model_path'])}")
    return joblib.load(path), f"{name}/{version.version}"


def register(client, cfg, run_id=None):
    if run_id is None:
        if not Path(LAST_RUN).exists():
            logger.error("No run recorded here yet: run ids-train first, or pass --run-id")
            return 1
        run_id = Path(LAST_RUN).read_text().strip()
    tags = client.get_run(run_id).data.tags
    if tags.get("gate_passed") != "true":
        logger.error("Run %s did not pass the gate on the frozen holdout: tracked, but not registered", run_id)
        return 1
    if tags.get("capture_features_included") == "true":
        logger.error("Run %s used capture features: tracked, but never registered", run_id)
        return 1
    if tags.get("git_dirty") != "false":
        logger.error("Run %s came from uncommitted changes: commit, train again, then register", run_id)
        return 1
    version = mlflow.register_model(tags["model_uri"], cfg["mlflow"]["model_name"])
    client.set_model_version_tag(cfg["mlflow"]["model_name"], version.version, "run_id", run_id)
    logger.info("Registered run %s as %s version %s", run_id, cfg["mlflow"]["model_name"], version.version)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Work with the MLflow model registry.")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--run-id")
    alias = sub.add_parser("alias")
    alias.add_argument("name")
    alias.add_argument("version")
    card = sub.add_parser("card")
    card.add_argument("version")
    card.add_argument("path")
    sub.add_parser("show")
    args = parser.parse_args(argv)

    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    client = MlflowClient()
    name = cfg["mlflow"]["model_name"]

    if args.command == "register":
        sys.exit(register(client, cfg, args.run_id))
    if args.command == "alias":
        client.set_registered_model_alias(name, args.name, args.version)
        logger.info("%s@%s now points at version %s", name, args.name, args.version)
    elif args.command == "card":
        client.update_model_version(name, args.version, description=Path(args.path).read_text())
        logger.info("Model card %s attached to %s version %s", args.path, name, args.version)
    elif args.command == "show":
        try:
            model = client.get_registered_model(name)
        except mlflow.exceptions.MlflowException:
            logger.error("No model called %s is registered yet: run ids-train, then ids-registry register", name)
            sys.exit(1)
        aliases = {}
        for alias_name, version in model.aliases.items():
            aliases.setdefault(version, []).append(alias_name)
        for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
            run = client.get_run(v.run_id)
            print(f"version {v.version}  {cfg['gate_metric']} {run.data.metrics.get(cfg['gate_metric'], float('nan')):.3f}"
                  f"  seed {run.data.params.get('seed')}  {' '.join(aliases.get(v.version, []))}")


if __name__ == "__main__":
    main()
