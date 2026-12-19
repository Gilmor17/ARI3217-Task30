"""The quality gate (Session 5), for the Task 30 intrusion detector.

Exit codes of ids-gate: 0 pass, 1 below the threshold, 2 the frozen holdout has changed, 3 a file is missing.
  ids-gate                  frozen holdout (train Mon-Wed, score Thu-Fri)
  ids-gate --split random   random 50/50 split of all days, for comparison
  ids-gate --fingerprints   print the holdout's SHA-256 lines for config.yaml
"""
import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv

from ids.checks import check_model_input, check_split
from ids.config import load_config
from ids.data import FILES, get_raw, load_all
from ids.features import prepare
from ids.model import at_budget, auroc_by_label, fit_lgb

logger = logging.getLogger(__name__)
METRICS = ["macro_recall", "macro_roc_auc"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def holdout_paths(cfg):
    """The raw capture files of the holdout days, by file name."""
    raw = Path(os.environ.get("DATA_DIR", cfg["data_dir"])) / "raw" / "cicids2017"
    return {f: get_raw(f, raw, cfg["kaggle_handle"]) for f, day, _ in FILES if day in cfg["test_days"]}


def changed_files(paths, expected):
    """Names of holdout files whose fingerprint is missing or differs from config.yaml."""
    return [name for name, path in paths.items() if expected.get(name) != sha256(path)]


def bootstrap_macro_recall(alert, eval_mask, y, label, labels, seed, rounds):
    """95 % interval: resample each attack type's flows with replacement, threshold fixed."""
    rng = np.random.default_rng(seed)
    hits = [alert[eval_mask & (y == 1) & (label == lab)].astype(float) for lab in labels]
    values = [np.mean([h[rng.integers(0, len(h), len(h))].mean() for h in hits]) for _ in range(rounds)]
    return np.percentile(values, [2.5, 97.5])


def bootstrap_macro_auc(score, eval_mask, y, label, labels, seed, rounds):
    """95 % interval for macro ROC-AUC: resample benign and each attack type."""
    rng = np.random.default_rng(seed)
    ben = score[eval_mask & (y == 0)]
    att = {lab: score[eval_mask & (label == lab)] for lab in labels}
    values = []
    for _ in range(rounds):
        b = np.sort(ben[rng.integers(0, len(ben), len(ben))])
        aucs = []
        for a in att.values():
            a = a[rng.integers(0, len(a), len(a))]
            # AUC = P(attack score > benign score), ties count half
            below = np.searchsorted(b, a, side="left")
            equal = np.searchsorted(b, a, side="right") - below
            aucs.append((below + 0.5 * equal).mean() / len(b))
        values.append(np.mean(aucs))
    return np.percentile(values, [2.5, 97.5])


def run(cfg, split="holdout", seed=None, keep_capture=False):
    """Train exactly as ids-train does and score one split. Returns every number the gate and MLflow need."""
    seed = cfg["seed"] if seed is None else seed
    flows, flow_index, quality = load_all(cfg)
    d = prepare(flows, flow_index, quality, {**cfg, "seed": seed})
    X, y, label = d["X"], d["y"], d["label"]
    features = d["all_features"] if keep_capture else d["features"]
    if split == "holdout":
        check_split(label, y, d["train_d"], d["test_d"])
        fit, calib, ev, labels = d["fit"], d["calib"], d["test_d"], d["unseen"]
    else:
        rng = np.random.default_rng(seed)
        half = rng.random(len(y)) < 0.5
        calib = half & (y == 0) & (rng.random(len(y)) < cfg["calib_frac"])
        fit, ev = half & ~calib, ~half
        labels = sorted(set(label[ev & (y == 1)]))
    if not keep_capture:
        check_model_input(X.loc[fit], features, cfg["capture_features"])
    model = fit_lgb(X, y, fit, features, seed)
    score = model.predict_proba(X[features])[:, 1]
    thr, alert, fpr, recall = at_budget(score, calib, ev, y, label, d["fpr_budget"])
    recall = recall.reindex(labels)
    auc = auroc_by_label(score, ev, y, label, labels)
    return {
        "model": model, "threshold": float(thr), "features": features, "split": split, "seed": seed,
        "keep_capture": keep_capture, "labels": labels, "fpr_budget": d["fpr_budget"], "fpr": float(fpr),
        "recall": recall, "auc": auc, "alert": alert, "score": score, "eval": ev, "y": y, "label": label,
        "metrics": {"macro_recall": float(recall.mean()), "macro_roc_auc": float(auc.mean()), "realised_fpr": float(fpr)},
        "rows": {"fit": int(fit.sum()), "calib": int(calib.sum()), "eval": int(ev.sum()), "eval_attacks": int((ev & (y == 1)).sum())},
    }


def intervals(r, rounds):
    args = (r["eval"], r["y"], r["label"], r["labels"], r["seed"])
    return {"macro_recall": bootstrap_macro_recall(r["alert"], *args, rounds),
            "macro_roc_auc": bootstrap_macro_auc(r["score"], *args, max(50, rounds // 10))}


def save_bundle(r, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": r["model"], "threshold": r["threshold"], "features": r["features"]}, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the detector and apply the quality gate.")
    parser.add_argument("--split", choices=["holdout", "random"], default="holdout")
    parser.add_argument("--fingerprints", action="store_true", help="print the holdout fingerprints for config.yaml")
    args = parser.parse_args(argv)
    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()

    # 0. The holdout files must exist.
    try:
        paths = holdout_paths(cfg)
    except Exception as err:
        logger.error("Cannot run the gate: a holdout file is missing (%s)", err)
        sys.exit(3)
    if args.fingerprints:
        print("holdout_sha256:")
        for name, path in paths.items():
            print(f'  "{name}": "{sha256(path)}"')
        sys.exit(0)

    # 1. The goalposts: refuse to run if the frozen holdout has changed.
    changed = changed_files(paths, cfg.get("holdout_sha256") or {})
    if changed:
        logger.error("Holdout fingerprint changed or missing for: %s", ", ".join(changed))
        sys.exit(2)

    # 2. and 3. Train exactly as ids-train does, and score the chosen split.
    r = run(cfg, args.split)
    ci = intervals(r, cfg.get("gate_rounds", 1000))
    baseline = {"macro_recall": r["fpr_budget"], "macro_roc_auc": 0.5}
    where = "frozen holdout, Thu-Fri" if args.split == "holdout" else "random 50 % of all days"
    print(f"Scored on the {where}: {r['rows']['eval']} flows, {r['rows']['eval_attacks']} attacks, "
          f"{len(r['labels'])} attack types")
    print(f"  alert budget {r['fpr_budget']:.4%} of benign flows, threshold {r['threshold']:.3f}, "
          f"realised {r['fpr']:.4%}")
    print(f"  {'metric':<15}{'value':>8}{'baseline':>10}   95 % interval")
    for m in METRICS:
        lo, hi = ci[m]
        print(f"  {m:<15}{r['metrics'][m]:>8.3f}{baseline[m]:>10.4f}   {lo:.3f} to {hi:.3f}")
    print("  per attack type (recall at budget / ROC-AUC):")
    for lab in r["labels"]:
        print(f"    {lab:<28}{r['recall'][lab]:>7.3f}{r['auc'][lab]:>8.3f}")
    print("  baseline: a random scorer at the same alert budget (recall = budget) or a coin flip (ROC-AUC 0.5)")

    # 4. The gate. The gated model is saved, so `make build` packages exactly this model.
    if args.split == "holdout":
        save_bundle(r, os.environ.get("MODEL_PATH", cfg["model_path"]))
    name, threshold = cfg["gate_metric"], cfg["gate_threshold"]
    value = r["metrics"][name]
    if value < threshold:
        print(f"GATE FAIL: {name} {value:.3f} is below {threshold:.3f}")
        sys.exit(1)
    print(f"GATE PASS: {name} {value:.3f} meets {threshold:.3f}")
    sys.exit(0)


if __name__ == "__main__":
    main()
