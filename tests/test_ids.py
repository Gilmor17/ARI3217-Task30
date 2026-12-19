import numpy as np
import pandas as pd
import pytest

from ids.checks import check_model_input, check_split
from ids.data import clean_names
from ids.model import at_budget

CAPTURE = ["Destination Port", "Init_Win_bytes_forward", "Init_Win_bytes_backward"]


def test_split_rejects_label_on_both_days():
    label = np.array(["BENIGN", "DDoS", "DDoS"])
    y = np.array([0, 1, 1])
    train_d = np.array([True, True, False])
    with pytest.raises(ValueError):
        check_split(label, y, train_d, ~train_d)


def test_split_accepts_clean_day_split():
    label = np.array(["DoS Hulk", "BENIGN", "DDoS"])
    y = np.array([1, 0, 1])
    train_d = np.array([True, True, False])
    check_split(label, y, train_d, ~train_d)


def test_capture_feature_rejected():
    X = pd.DataFrame({"Flow Duration": [1.0], "Destination Port": [80.0]})
    with pytest.raises(ValueError):
        check_model_input(X, ["Flow Duration", "Destination Port"], CAPTURE)


def test_infinity_rejected():
    X = pd.DataFrame({"Flow Bytes/s": [1.0, np.inf]})
    with pytest.raises(ValueError):
        check_model_input(X, ["Flow Bytes/s"], CAPTURE)


def test_clean_names_renames_duplicate_column(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text(" Fwd Header Length, Fwd Header Length, Label\n1,1,BENIGN\n")
    assert clean_names(f) == ["Fwd Header Length", "Fwd Header Length.1", "Label"]


def test_threshold_keeps_false_positives_within_budget():
    rng = np.random.default_rng(0)
    score = rng.random(10_000)
    y = np.zeros(10_000, int)
    label = np.array(["BENIGN"] * 10_000)
    calib = np.arange(10_000) < 5_000
    _, _, fpr, _ = at_budget(score, calib, ~calib, y, label, fpr=0.01)
    assert fpr < 0.02
