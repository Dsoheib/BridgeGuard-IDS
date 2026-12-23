"""The supervised reference on all six attacks, from the existing result files (no new scoring).

Training (vitaldb/run.py, sup-train): fitting zone (MIMIC Zone A, VitalDB V-A), all complete hours, clean hours
label 0 and the attacked hours of all six attacks x 3 copies label 1 (bed level: the attacked bed's hours); calibration
on the calibration zone (B, V-B); random forest, 500 trees, balanced classes, random_state = seed.
Planned (VitalDB protocol section 8) on VitalDB; exploratory on MIMIC-III (scored after the closed looks).
Writes results/audit/forest_all_attacks.json.
"""
import json
from pathlib import Path

L = lambda p: json.loads(Path(p).read_text())
ATT = ["A5-S", "A5-R", "A5-P", "A5-M", "A5-U", "A2"]
FILES = {"MIMIC ward (Zone C)": ("results/supervised_mimic/supervised_ward.json", "exploratory", "Zone A", "Zone B"),
         "MIMIC bed (Zone D)": ("results/supervised_mimic/supervised_bed.json", "exploratory", "Zone A", "Zone B"),
         "VitalDB ward (V-C)": ("results/vitaldb/supervised_ward.json", "planned", "V-A", "V-B"),
         "VitalDB bed (V-C)": ("results/vitaldb/supervised_bed.json", "planned", "V-A", "V-B")}
out = {}
for name, (p, status, train, cal) in FILES.items():
    d = L(p)
    r = d["seeds"]["0"]["Supervised RF (labels)"]
    c = r["clean"]
    t = c.get("calibration_test") or c["ward_calibration_test"]
    cells = {}
    for a in ATT:
        x = r["copies"][f"{a}_copy0"]
        ch = x.get("chance_episodes")
        cells[a] = {"detected": x["episodes_detected"], "chance": ch,
                    "all_runs": [d["seeds"][s]["Supervised RF (labels)"]["copies"][f"{a}_copy{k}"]["episodes_detected"]
                                 for s in d["seeds"] for k in range(3)]}
    out[name] = {"status": status, "trained_on": train + " (all hours; six attacks x 3 copies)", "calibrated_on": cal,
                 "false_alarms": t["false_alarms"], "hours": t["hours"], "fa_test_rejected": t["rejected"],
                 "fa_test_reject_at": t["reject_at_or_above"], "cells_seed0_copy0": cells}
    print(name, status, f"FA {t['false_alarms']}/{t['hours']}", "rejected" if t["rejected"] else "not rejected",
          {a: (v["detected"], v["chance"], f"{min(v['all_runs'])}-{max(v['all_runs'])}") for a, v in cells.items()})
Path("results/audit/forest_all_attacks.json").write_text(json.dumps(out, indent=1))
