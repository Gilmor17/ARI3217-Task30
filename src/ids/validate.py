"""Data validation (Session 5): every raw capture file is checked against one schema before anything trains.

The schema accepts the quirks the dataset card documents (infinities and missing values in the two rate
columns, negative Init_Win_bytes, the duplicated Fwd Header Length) and rejects anything else.
Exit code 0 if every file and the day split are valid, 1 otherwise.
"""
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import pyarrow as pya
import pyarrow.csv as pc
from dotenv import load_dotenv

from ids.config import load_config
from ids.data import FILES, PERSONAL, clean_names, get_raw

logger = logging.getLogger(__name__)

KNOWN_LABELS = [
    "BENIGN", "FTP-Patator", "SSH-Patator", "DoS slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye",
    "Heartbleed", "Web Attack \u2013 Brute Force", "Web Attack \u2013 XSS", "Web Attack \u2013 Sql Injection",
    "Infiltration", "Bot", "PortScan", "DDoS",
]
# Documented on the card: division by a zero duration gives missing or infinite rates in these two columns only.
MAY_BE_MISSING = {"Flow Bytes/s", "Flow Packets/s"}
REQUIRED = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Header Length", "Fwd Header Length.1"]
CHECKS = {
    "Destination Port": [pa.Check.in_range(0, 65535)],
    "Total Fwd Packets": [pa.Check.ge(0)],
    "Total Backward Packets": [pa.Check.ge(0)],
    "Total Length of Fwd Packets": [pa.Check.ge(0)],
    "Total Length of Bwd Packets": [pa.Check.ge(0)],
}


def schema_for(columns):
    """One schema for every file: the feature columns of the first file, all numeric, plus a known label."""
    cols = {c: pa.Column(float, CHECKS.get(c, []), nullable=c in MAY_BE_MISSING) for c in columns if c != "Label"}
    cols["Label"] = pa.Column(str, pa.Check.isin(KNOWN_LABELS))
    return pa.DataFrameSchema(cols, strict=True)


def read_file(path):
    names = clean_names(path)
    keep = [c for c in names if c not in PERSONAL]
    types = {c: (pya.string() if c == "Label" else pya.float64()) for c in keep}
    df = pc.read_csv(path, read_options=pc.ReadOptions(column_names=names, skip_rows=1),
                     convert_options=pc.ConvertOptions(include_columns=keep, column_types=types)).to_pandas()
    df["Label"] = df["Label"].str.replace("\ufffd", "\u2013", regex=False).str.strip()
    return df


def validate_file(path, schema):
    """Return the set of labels in the file, or raise pandera's SchemaErrors listing every bad value."""
    df = read_file(path)
    schema.validate(df, lazy=True)
    return set(df["Label"].unique())


def check_split(labels_by_day, train_days, test_days):
    """No attack type may appear on both a training day and a holdout day."""
    train = set().union(*(labels_by_day.get(d, set()) for d in train_days)) - {"BENIGN"}
    test = set().union(*(labels_by_day.get(d, set()) for d in test_days)) - {"BENIGN"}
    return sorted(train & test)


def main():
    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    raw = Path(os.environ.get("DATA_DIR", cfg["data_dir"])) / "raw" / "cicids2017"
    failed, schema, labels_by_day = False, None, {}
    for fname, day, _ in FILES:
        try:
            path = get_raw(fname, raw, cfg["kaggle_handle"])
            if schema is None:
                columns = [c for c in clean_names(path) if c not in PERSONAL]
                missing = [c for c in REQUIRED if c not in columns]
                if missing:
                    logger.error("%s lacks required columns: %s", fname, missing)
                    sys.exit(1)
                schema = schema_for(columns)
            labels = validate_file(path, schema)
            labels_by_day.setdefault(day, set()).update(labels)
            logger.info("%s: valid, labels %s", fname, sorted(labels - {"BENIGN"}) or "benign only")
        except pa.errors.SchemaErrors as err:
            failed = True
            cases = err.failure_cases
            logger.error("%s failed validation (%d problems):\n%s", fname, len(cases), cases.head(20).to_string())
        except FileNotFoundError:
            failed = True
            logger.error("%s not found", fname)
    if not failed:
        shared = check_split(labels_by_day, cfg["train_days"], cfg["test_days"])
        if shared:
            failed = True
            logger.error("The split is broken: attack types on both sides: %s", shared)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    main()
