"""(Added after the looks; approximate): which low-rate cells are above chance?

For each study (MIMIC ward and bed, VitalDB ward and bed), seed 0, copy 0, ten label-free scorers x five low-rate
attacks = 50 cells. One-sided binomial test of the detected count against the cell's chance level,
X ~ Binomial(30, chance / 30), p = P(X >= detected), Holm over the 50 cells of each study. Approximate: the chance level
is itself estimated from the clean false-alarm rate, and episodes differ in length. Ward chance levels are computed
exactly per episode from the copy windows already on disk (no scoring); bed chance levels are the stored ones.
Writes results/audit/above_chance.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

L = lambda p: json.loads(Path(p).read_text())
SC = ["BridgeGuard (IF rank)", "IF (raw, default)", "OCSVM", "LOF", "kNN (k=5)", "ECOD", "Rate threshold",
      "CUSUM (alert rate)", "KitNET", "LSTM-AE"]
LOW = ["A5-S", "A5-R", "A5-P", "A5-M", "A5-U"]
STUDIES = {
    "MIMIC ward (Zone C)": ("results/testbed/eval_zoneC.json", "ward", "testbed_data/windows/zone_C_hours.csv",
                            "testbed_data/windows/zone_C_{}.csv", "testbed_data/injected/episodes.json"),
    "MIMIC bed (Zone D)": ("results/perbed/eval_zoneD.json", "bed", None, None, None),
    "VitalDB ward (V-C)": ("results/vitaldb/ward/eval_VC.json", "ward", "vitaldb_data/windows/zone_VC_hours.csv",
                           "vitaldb_data/windows/zone_VC_{}.csv", "vitaldb_data/injected_ward/episodes.json"),
    "VitalDB bed (V-C)": ("results/vitaldb/bed/eval_VC.json", "bed", None, None, None),
}


def overlap_hours(copy_csv, clean, ep):
    w = pd.read_csv(copy_csv, usecols=["window_start_time", "window_end_time"], parse_dates=["window_start_time", "window_end_time"])
    h = clean[["window_start_time"]].merge(w, on="window_start_time", how="left")
    s, e = h["window_start_time"].values, h["window_end_time"].values
    return [int(((s <= np.datetime64(pd.Timestamp(r["end"]))) & (e > np.datetime64(pd.Timestamp(r["start"])))).sum())
            for _, r in ep.iterrows()]


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def main():
    out = {"status": "added after the looks; approximate (chance level estimated)", "studies": {}}
    for name, (evp, level, clean_p, copy_p, ep_p) in STUDIES.items():
        ev = L(evp)["seeds"]["0"]
        n_e = {}
        if level == "ward":
            clean = pd.read_csv(clean_p, usecols=["window_start_time"], parse_dates=["window_start_time"])
            eps = pd.DataFrame(L(ep_p))
            for a in LOW:
                n_e[a] = overlap_hours(copy_p.format(f"{a}_copy0"), clean, eps[(eps["attack"] == a) & (eps["copy"] == 0)])
        cells = []
        for m in SC:
            r = ev[m]
            for a in LOW:
                c = r["copies"][f"{a}_copy0"]
                if level == "ward":
                    fpr = r["clean"]["false_alarms"] / r["clean"]["hours"]
                    chance = float(sum(1 - (1 - fpr) ** n for n in n_e[a]))
                else:
                    chance = c["chance_episodes"]
                k = c["episodes_detected"]
                p = float(binom.sf(k - 1, 30, min(chance / 30, 1.0))) if k > 0 else 1.0
                cells.append({"scorer": m, "attack": a, "detected": k, "chance": round(chance, 2), "p": p})
        adj = holm(np.array([c["p"] for c in cells]))
        for c, q in zip(cells, adj):
            c["holm_p"] = float(q)
            c["above_chance"] = bool(q < 0.05)
        out["studies"][name] = {"cells": cells, "above": [(c["scorer"], c["attack"], c["detected"], c["chance"], round(c["holm_p"], 4))
                                                          for c in cells if c["above_chance"]]}
        bg = next(c for c in cells if c["scorer"] == SC[0] and c["attack"] == "A5-R")
        print(f"\n{name}: above chance after Holm:")
        for x in out["studies"][name]["above"]:
            print("  ", x)
        print(f"   BridgeGuard Replay: {bg['detected']}/30, chance {bg['chance']}, Holm p {bg['holm_p']:.4f}")
    Path("results/audit/above_chance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
