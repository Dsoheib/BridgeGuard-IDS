import gzip
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "vitaldb")
sys.path.insert(0, "testbed")
import generate as G  # noqa: E402
from bridgeguard.supervised import SupervisedRF  # noqa: E402


@pytest.mark.parametrize("args", [["vitaldb/fetch.py", "--zone", "VC"], ["vitaldb/generate.py", "--zone", "VB"],
                                  ["vitaldb/generate.py", "--zone", "VC"],
                                  ["vitaldb/run.py", "--stage", "windows", "--zone", "VC"]])
def test_test_zone_needs_allow_zone(args):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    assert r.returncode != 0 and "PermissionError" in r.stderr


def test_load_case_seconds_missing_and_last_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TRACKS", tmp_path)
    tracks = {"HR": 1, "SpO2": 2, "RESP": 3}
    rows = {1: "Time,HR\n10.4,80\n10.6,81\n12.0,0\n14.1,82\n", 2: "Time,SpO2\n11.0,97\n", 3: "Time,RR\n"}
    for tid, txt in rows.items():
        (tmp_path / f"{tid}.csv.gz").write_bytes(gzip.compress(txt.encode()))
    df = G.load_case(tracks, 0)
    assert list(df["t"]) == [0, 1, 2, 3, 4]                  # seconds 10..14, first present second is 0
    assert df["HR"].tolist()[:2] == [80, 81]                  # 10.4 -> 10, 10.6 -> 11
    assert np.isnan(df["HR"].iloc[2])                         # a zero is missing
    assert df["HR"].iloc[4] == 82 and df["SpO2"].iloc[1] == 97 and df["RESP"].isna().all()


def test_supervised_reference_keeps_the_label_firewall():
    X = pd.DataFrame({"f": [0.0, 1.0, 0.0, 1.0], "label": [0, 1, 0, 1]})
    with pytest.raises(Exception):
        SupervisedRF(["f"], {}, 0, n_estimators=5).fit(X, [0, 1, 0, 1])
    m = SupervisedRF(["f"], {}, 0, n_estimators=5).fit(X[["f"]], [0, 1, 0, 1])
    assert m.score(X[["f"]]).shape == (4,)


def test_zone_lists_are_subject_disjoint():
    z = json.load(open("lockbox/vitaldb_zones.json"))["zones"]
    s = [set(z[k]["subjects"]) for k in ("VA", "VB", "VC")]
    c = [set(z[k]["cases"]) for k in ("VA", "VB", "VC")]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2])
    assert not (c[0] & c[1] or c[0] & c[2] or c[1] & c[2])
