import argparse
import json
import time
import urllib.request

import joblib
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--rate", type=float, default=20, help="requests per second")
p.add_argument("--duration", type=int, default=300, help="seconds")
p.add_argument("--url", default="http://localhost:8888/score")
a = p.parse_args()

feats = joblib.load("models/ids.joblib")["features"]
f = pd.read_parquet("data/processed/30_flows_sample.parquet")
f = f[f.seg >= 3]                                               # Thursday and Friday files only
n = int(a.rate * a.duration)
f = f.sample(n, weights="weight", replace=True, random_state=3217)   # weights give the real traffic mix
X = f[feats].replace([np.inf, -np.inf], np.nan)
bodies = [json.dumps({"features": {k: (None if pd.isna(v) else float(v)) for k, v in r.items()}}).encode()
          for r in X.to_dict("records")]

lat, errors = [], 0
start = time.time()
for i, body in enumerate(bodies):
    time.sleep(max(0, start + i / a.rate - time.time()))
    t = time.perf_counter()
    try:
        req = urllib.request.Request(a.url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5).read()
        lat.append(time.perf_counter() - t)
    except Exception:
        errors += 1
elapsed = time.time() - start
ms = np.array(lat) * 1000
print(f"sent {n} requests in {elapsed:.0f}s ({n / elapsed:.1f}/s) · errors {errors}")
print(f"latency ms · p50 {np.percentile(ms, 50):.1f} · p95 {np.percentile(ms, 95):.1f} · p99 {np.percentile(ms, 99):.1f}")
