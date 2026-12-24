"""Replay (A5-R) and Flood (A2) alert times of the simulated development stream.

The testbed injectors use only the timestamps of the emergency rows of the two development files. When those files
are not present, the published times in data/dev_alert_times.csv.gz are used instead; episode timing drawn from them is
identical (see data/DEV_TIMING.md).
"""
from pathlib import Path

import pandas as pd

TIMES = Path(__file__).resolve().parents[1] / "data" / "dev_alert_times.csv.gz"
COLUMNS = ["timestamp", "type", "topic", "heart_rate", "emergency_type", "message"]


def emergencies(path):
    """Emergency rows of a development file, in file order; from the published times if the file is absent."""
    if Path(path).exists():
        d = pd.read_csv(path, usecols=COLUMNS)
        d = d[d["type"] == "emergency"].reset_index(drop=True)
    else:
        attack = {"attack5_interleaved.csv": "A5-R", "attack2_interleaved.csv": "A2"}[Path(path).name]
        t = pd.read_csv(TIMES)
        d = pd.DataFrame({"timestamp": t.loc[t["attack"] == attack, "timestamp"].values})
        for c in COLUMNS[1:]:
            d[c] = None
        d["type"] = "emergency"
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    return d
