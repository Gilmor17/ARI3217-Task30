import numpy as np

META = ["zero_payload", "fp", "seg", "pos", "weight", "label", "segment", "day", "decile"]

def clean_input(df):
    """The one cleaning step shared by training and serving: infinity becomes missing."""
    return df.replace([np.inf, -np.inf], np.nan)


def prepare(flows, flow_index, quality, cfg):
    seed = cfg["seed"]
    train_days, test_days = cfg["train_days"], cfg["test_days"]
    constant = [c for c in quality["min"] if quality["min"][c] == quality["max"][c]]
    all_features = [c for c in flows.columns if c not in META + constant + ["Fwd Header Length.1"]]
    features = [c for c in all_features if c not in cfg["capture_features"]]
    X = clean_input(flows[all_features])
    y = (flows.label != "BENIGN").to_numpy().astype(int)
    label = flows.label.astype(str).to_numpy()
    w = flows.weight.to_numpy()
    train_d = flows.day.isin(train_days).to_numpy()
    test_d = flows.day.isin(test_days).to_numpy()
    rng = np.random.default_rng(seed)
    calib = train_d & (y == 0) & (rng.random(len(y)) < cfg["calib_frac"])   # benign flows never trained on: they set the threshold
    fit = train_d & ~calib
    benign = (flow_index.label == "BENIGN")
    benign_per_hour_train = int((flow_index.day.isin(train_days) & benign).sum()) / (len(train_days) * cfg["capture_hours_per_day"])
    benign_per_hour_test = int((flow_index.day.isin(test_days) & benign).sum()) / (len(test_days) * cfg["capture_hours_per_day"])
    return {
        "X": X, "y": y, "label": label, "w": w, "features": features, "all_features": all_features,
        "train_d": train_d, "test_d": test_d, "calib": calib, "fit": fit,
        "seen": sorted(set(label[fit & (y == 1)])), "unseen": sorted(set(label[test_d & (y == 1)])),
        "benign_per_hour_train": benign_per_hour_train, "benign_per_hour_test": benign_per_hour_test,
        "fpr_budget": cfg["analyst_capacity_per_hour"] / benign_per_hour_train,
    }
