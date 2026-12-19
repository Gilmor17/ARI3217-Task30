import numpy as np
import pandas as pd
from dotenv import load_dotenv

from ids.config import load_config
from ids.data import load_all


def main():
    load_dotenv()
    cfg = load_config()
    flows, flow_index, quality = load_all(cfg)
    lab = flow_index.label.astype(str)
    attack = lab != "BENIGN"
    pd.set_option("display.width", 160)

    print("\n== Quirk 1: attack types by day (each type on one day only)")
    print(flow_index[attack].groupby("label", observed=True).day.unique().to_string())

    print("\n== Quirk 2: duplicates and contradictions")
    dup = flow_index.duplicated(["fp", "label"])
    n_lab = flow_index.groupby("fp").label.nunique()
    conflict = flow_index.fp.isin(n_lab.index[n_lab > 1])
    print(f"exact duplicate flows: {dup.sum():,} ({dup.mean():.1%})")
    print(f"vectors with two labels: {(n_lab > 1).sum():,}, covering {conflict.sum():,} flows")

    print("\n== Quirk 3: infinite, missing, negative values")
    print("inf:", quality["inf"])
    print("nan:", quality["nan"])
    print("negative:", quality["neg"])

    print("\n== Quirk 4: attack flows with no payload")
    zp = flow_index[attack].groupby("label", observed=True).zero_payload.agg(["size", "sum", "mean"])
    print(zp.rename(columns={"size": "flows", "sum": "no payload", "mean": "share"}).to_string())

    print("\n== Quirk 5: capture features (share of flows per label)")
    for col, val in [("Destination Port", 80), ("Destination Port", 444), ("Init_Win_bytes_forward", 29200)]:
        share = (flows[col] == val).groupby(flows.label.astype(str)).mean()
        print(f"{col} = {val}:", ", ".join(f"{k} {v:.0%}" for k, v in share.sort_values(ascending=False).items() if v >= 0.5))

    print("\n== Not on the card? min_seg_size_forward, most common value per label")
    top = flows.groupby(flows.label.astype(str))["min_seg_size_forward"].agg(lambda s: s.value_counts(normalize=True).head(1))
    print(top.to_string())


if __name__ == "__main__":
    main()
