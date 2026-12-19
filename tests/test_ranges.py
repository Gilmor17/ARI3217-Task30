"""Property-based tests (Session 5): rules that must hold for every input, not just a few examples."""
import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from ids.evaluate import bootstrap_macro_recall
from ids.features import clean_input
from ids.model import at_budget

values = st.floats(allow_nan=True, allow_infinity=True, width=64)


@settings(max_examples=200, deadline=None)
@given(st.lists(values, min_size=1, max_size=50))
def test_clean_input_never_passes_an_infinity(xs):
    out = clean_input(pd.DataFrame({"Flow Bytes/s": xs}))
    assert not np.isinf(out.to_numpy(dtype="float64")).any()


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10_000), budget=st.floats(0.001, 0.2))
def test_threshold_respects_the_alert_budget_on_its_own_calibration_flows(seed, budget):
    rng = np.random.default_rng(seed)
    n = 4000
    score = rng.random(n)
    y = (rng.random(n) < 0.3).astype(int)
    label = np.where(y == 1, "DDoS", "BENIGN")
    calib = (y == 0) & (np.arange(n) % 2 == 0)
    _, alert, _, recall = at_budget(score, calib, ~calib, y, label, budget)
    assert alert[calib].mean() <= budget + 1 / calib.sum()
    assert ((recall >= 0) & (recall <= 1)).all()


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_bootstrap_interval_is_ordered_and_in_range(seed):
    rng = np.random.default_rng(seed)
    n = 600
    y = np.r_[np.zeros(300, int), np.ones(300, int)]
    label = np.r_[["BENIGN"] * 300, ["Bot"] * 150, ["DDoS"] * 150]
    alert = rng.random(n) < 0.4
    lo, hi = bootstrap_macro_recall(alert, np.ones(n, bool), y, label, ["Bot", "DDoS"], seed, rounds=200)
    assert 0.0 <= lo <= hi <= 1.0
