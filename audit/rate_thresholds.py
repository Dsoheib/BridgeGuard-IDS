"""(Added after the looks.) The rate rule's alarm threshold in alerts per hour, as set on the calibration zones.

The rate rule scores an hour by its alert count. An hour alarms when its conformal p-value against the calibration
hours is at most alpha (ward) or alpha/4 (per bed). The threshold is the smallest count that reaches that p-value.
Reads Zone B and V-B hours only. Writes results/audit/rate_thresholds.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ZONES = {("MIMIC-III", "ward"): "testbed_data/windows/zone_B_hours.csv",
         ("MIMIC-III", "bed"): "testbed_data/bedwindows/zone_B_hours.csv",
         ("VitalDB", "ward"): "vitaldb_data/windows/zone_VB_hours.csv",
         ("VitalDB", "bed"): "vitaldb_data/bedwindows/zone_VB_hours.csv"}


def threshold(cal, a):
    """Smallest score s with (1 + #{cal >= s}) / (n + 1) <= a, searched over the observed values and one above."""
    cal = np.sort(cal)
    for s in np.unique(np.r_[cal, cal.max() + 1]):
        if (1 + (cal >= s).sum()) / (len(cal) + 1) <= a:
            return float(s)


def main():
    alpha = yaml.safe_load(open("configs/protocol.yaml"))["detector"]["alpha"]
    out = {"status": "added after the looks", "alpha": alpha, "thresholds": {}}
    for (src, level), path in ZONES.items():
        cal = pd.read_csv(path)["alert_frequency_per_hour"].fillna(0).values.astype(float)
        a = alpha if level == "ward" else alpha / 4
        out["thresholds"][f"{src} {level}"] = {"alerts_per_hour": threshold(cal, a), "p_level": a,
                                               "calibration_hours": int(len(cal)),
                                               "calibration_mean": round(float(cal.mean()), 2)}
    Path("results/audit/rate_thresholds.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
