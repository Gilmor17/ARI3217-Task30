"""The checks that guard the pipeline are tested too (Session 5)."""
import pandas as pd
import pandera.pandas as pa
import pytest

from ids.evaluate import changed_files, sha256
from ids.validate import check_split, schema_for

COLUMNS = ["Destination Port", "Total Fwd Packets", "Flow Bytes/s", "Label"]


def good_row(**change):
    row = {"Destination Port": 80.0, "Total Fwd Packets": 3.0, "Flow Bytes/s": float("inf"), "Label": "BENIGN"}
    row.update(change)
    return pd.DataFrame([row])


def test_schema_accepts_a_good_row_with_a_documented_infinity():
    schema_for(COLUMNS).validate(good_row(), lazy=True)


@pytest.mark.parametrize("change", [
    {"Label": "Hacker"},                 # unknown label
    {"Total Fwd Packets": -1.0},         # negative count
    {"Destination Port": 70000.0},       # impossible port
])
def test_schema_rejects_bad_values(change):
    with pytest.raises(pa.errors.SchemaErrors):
        schema_for(COLUMNS).validate(good_row(**change), lazy=True)


def test_schema_rejects_an_extra_column():
    with pytest.raises(pa.errors.SchemaErrors):
        schema_for(COLUMNS).validate(good_row().assign(Extra=1.0), lazy=True)


def test_split_check_names_a_shared_attack_type():
    days = {"Tue": {"BENIGN", "SSH-Patator"}, "Thu": {"BENIGN", "SSH-Patator", "Bot"}}
    assert check_split(days, ["Tue"], ["Thu"]) == ["SSH-Patator"]
    assert check_split({"Tue": {"BENIGN", "SSH-Patator"}, "Thu": {"Bot"}}, ["Tue"], ["Thu"]) == []


def test_a_changed_holdout_file_is_caught(tmp_path):
    f = tmp_path / "Friday.csv"
    f.write_text("a,b\n1,2\n")
    frozen = {"Friday.csv": sha256(f)}
    assert changed_files({"Friday.csv": f}, frozen) == []
    f.write_text("a,b\n1,3\n")
    assert changed_files({"Friday.csv": f}, frozen) == ["Friday.csv"]
