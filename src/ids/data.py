import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

logger = logging.getLogger(__name__)

FILES = [  # (file, day, segment) in capture order
    ("Monday-WorkingHours.pcap_ISCX.csv", "Mon", "Mon"),
    ("Tuesday-WorkingHours.pcap_ISCX.csv", "Tue", "Tue"),
    ("Wednesday-workingHours.pcap_ISCX.csv", "Wed", "Wed"),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", "Thu", "Thu am"),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Thu", "Thu pm"),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv", "Fri", "Fri am"),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "Fri", "Fri pm-1"),
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "Fri", "Fri pm-2"),
]
PERSONAL = ["Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP", "Source Port", "Src Port", "Timestamp"]
SEG_NAME = {k: s for k, (_, _, s) in enumerate(FILES)}
SEG_DAY = {k: d for k, (_, d, _) in enumerate(FILES)}


def get_raw(filename, raw_dir, kaggle_handle):
    local = raw_dir / filename
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download(kaggle_handle, path=filename))


def clean_names(path):
    """Header names without the leading spaces; the second 'Fwd Header Length' becomes 'Fwd Header Length.1'."""
    out = []
    for c in open(path, encoding="utf-8").readline().rstrip("\r\n").split(","):
        c = c.strip()
        out.append(c + ".1" if c in out else c)
    return out


def load_window(cfg):
    """Read each day's CSV once: quality statistics and a 64-bit fingerprint for EVERY flow, then a stated sample."""
    data_dir = Path(os.environ.get("DATA_DIR", cfg["data_dir"]))
    raw, processed = data_dir / "raw" / "cicids2017", data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    seed, benign_frac, attack_cap = cfg["seed"], cfg["benign_frac"], cfg["attack_cap"]
    c_flows, c_index, c_quality = (processed / f"30_{n}" for n in ["flows_sample.parquet", "flow_index.parquet", "quality.json"])
    if c_flows.exists() and c_index.exists() and c_quality.exists():
        return pd.read_parquet(c_flows), pd.read_parquet(c_index), json.load(open(c_quality))
    t = time.time()
    samples, index = [], []
    q = {"inf": {}, "nan": {}, "neg": {}, "min": {}, "max": {}, "dup_col_identical": True, "personal_found": []}
    for k, (fname, day, seg) in enumerate(FILES):
        path = get_raw(fname, raw, cfg["kaggle_handle"])
        names = clean_names(path)
        q["personal_found"] += [c for c in names if c in PERSONAL]
        feats = [c for c in names if c != "Label" and c not in PERSONAL]      # personal columns are never read
        tbl = pc.read_csv(path, read_options=pc.ReadOptions(column_names=names, skip_rows=1),
                          convert_options=pc.ConvertOptions(include_columns=feats + ["Label"],
                                                            column_types={**{c: pa.float64() for c in feats}, "Label": pa.string()}))
        df = tbl.to_pandas()
        del tbl
        label = df.pop("Label").str.replace("�", "–", regex=False).str.strip()   # the en dash was lost upstream
        n = len(df)
        # ---- quality on the full file, before any sampling ----
        for name_, mask in [("inf", np.isinf(df)), ("nan", df.isna()), ("neg", df < 0)]:
            for c, v in mask.sum().items():
                if v:
                    q[name_][c] = q[name_].get(c, 0) + int(v)
        finite = df.replace([np.inf, -np.inf], np.nan)
        for c, v in finite.min().items():
            q["min"][c] = min(q["min"].get(c, np.inf), float(v))
        for c, v in finite.max().items():
            q["max"][c] = max(q["max"].get(c, -np.inf), float(v))
        q["dup_col_identical"] &= bool(df["Fwd Header Length"].equals(df["Fwd Header Length.1"]))
        fp = pd.util.hash_pandas_object(df, index=False).to_numpy()            # one fingerprint per flow (features only)
        zero_payload = ((df["Total Length of Fwd Packets"] + df["Total Length of Bwd Packets"]) == 0).to_numpy()
        index.append(pd.DataFrame({"seg": np.int8(k), "pos": (np.arange(n) / n).astype("float32"), "label": label.to_numpy(),
                                   "fp": fp, "zero_payload": zero_payload}))
        # ---- sampling rule: benign_frac of benign flows, every attack flow up to attack_cap per label ----
        rng = np.random.default_rng(seed + k)
        keep, weight = np.zeros(n, bool), np.ones(n, "float32")
        for lab_, idx in pd.Series(np.arange(n)).groupby(label.to_numpy()):
            idx = idx.to_numpy()
            if lab_ == "BENIGN":
                pick = idx[rng.random(len(idx)) < benign_frac]
            else:
                pick = rng.choice(idx, attack_cap, replace=False) if len(idx) > attack_cap else idx
            keep[pick] = True
            weight[pick] = len(idx) / len(pick)
        s = df.loc[keep].astype("float32")
        s.insert(0, "label", label.to_numpy()[keep])
        s.insert(0, "weight", weight[keep])
        s.insert(0, "pos", (np.flatnonzero(keep) / n).astype("float32"))
        s.insert(0, "seg", np.int8(k))
        s.insert(0, "fp", fp[keep])
        s.insert(0, "zero_payload", zero_payload[keep])
        samples.append(s)
        del df, finite
    flows, idx_ = pd.concat(samples, ignore_index=True), pd.concat(index, ignore_index=True)
    for d in (flows, idx_):
        d["label"] = d["label"].astype("category")
    flows.to_parquet(c_flows)
    idx_.to_parquet(c_index)
    json.dump(q, open(c_quality, "w"))
    logger.info("read %d files and built the caches in %.0fs", len(FILES), time.time() - t)
    return flows, idx_, q


def load_all(cfg):
    flows, flow_index, quality = load_window(cfg)
    for d in (flows, flow_index):
        d["segment"] = d.seg.map(SEG_NAME)
        d["day"] = d.seg.map(SEG_DAY)
    return flows, flow_index, quality
