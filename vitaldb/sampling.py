"""Measured sampling interval of the three VitalDB tracks on V-A (fitting zone only).

For every V-A case and track: the median gap between consecutive samples (raw track times, before rounding to the
second). Writes results/vitaldb/sampling_interval.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

TRACKS = Path("vitaldb_data/tracks")


def main():
    zone = json.loads(Path("lockbox/vitaldb_zones.json").read_text())["zones"]["VA"]
    per = {"HR": [], "SpO2": [], "RESP": []}
    gaps_all = {k: [] for k in per}
    for c in zone["cases"]:
        for sig, tid in zone["tracks"][str(c)].items():
            t = pd.read_csv(TRACKS / f"{tid}.csv.gz").iloc[:, 0].to_numpy(float)
            t = np.sort(t[np.isfinite(t)])
            d = np.diff(t)
            if len(d):
                per[sig].append(float(np.median(d)))
                gaps_all[sig].append(d)
    out = {"zone": "VA", "cases": len(zone["cases"])}
    for sig in per:
        d = np.concatenate(gaps_all[sig])
        out[sig] = {"cases_with_samples": len(per[sig]), "median_of_case_medians_s": float(np.median(per[sig])),
                    "pooled_median_gap_s": float(np.median(d)), "share_of_gaps_within_0.1_s_of_2_s": float((np.abs(d - 2) <= 0.1).mean()),
                    "pooled_gap_p10_p90_s": [float(np.percentile(d, 10)), float(np.percentile(d, 90))]}
    Path("results/vitaldb/sampling_interval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
