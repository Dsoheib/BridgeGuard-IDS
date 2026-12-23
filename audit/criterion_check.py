"""Full-criterion check over every run, and the VitalDB predictions under two readings. Reads committed results only.

Criterion (gate rule applied to any scorer and run): Steady >= 24 and Replay >= 24 and the clean false-alarm test of
that scorer and seed not rejected. Predictions: protocol section 7 does not state which runs they cover, so they are
read (a) on seed 0, copy 0, where the gates are fixed, and (b) over all seeds and copies.
Writes results/audit/criterion_check.json.
"""
import json
from pathlib import Path

L = lambda p: json.loads(Path(p).read_text())
STUDIES = {"MIMIC ward (Zone C)": ("results/testbed/eval_zoneC.json", "results/supervised_mimic/supervised_ward.json", "ward"),
           "MIMIC bed (Zone D)": ("results/perbed/eval_zoneD.json", "results/supervised_mimic/supervised_bed.json", "bed"),
           "VitalDB ward (V-C)": ("results/vitaldb/ward/eval_VC.json", "results/vitaldb/supervised_ward.json", "ward"),
           "VitalDB bed (V-C)": ("results/vitaldb/bed/eval_VC.json", "results/vitaldb/supervised_bed.json", "bed")}
LOW = ["A5-S", "A5-R", "A5-P", "A5-M", "A5-U"]


def fa_test(r, level):
    c = r["clean"]
    return c["ward_calibration_test"] if level == "bed" else c.get("calibration_test")


def main():
    out = {"criterion": "Steady >= 24 and Replay >= 24 and false-alarm test not rejected", "studies": {}}
    for name, (evp, supp, level) in STUDIES.items():
        ev, sup = L(evp), L(supp)
        tests = ev.get("calibration_test_all", {})
        runs, passing, high = 0, [], []
        distinct, same_seeds = 0, []
        for group, data in (("label-free", ev), ("supervised", sup)):
            for m in data["seeds"]["0"]:                            # a scorer whose seeds give identical results
                v = {json.dumps({"c": data["seeds"][s][m]["copies"], "f": data["seeds"][s][m]["clean"]}, sort_keys=True)
                     for s in data["seeds"]}
                distinct += 3 * len(v)
                if len(v) == 1:
                    same_seeds.append(m)
            for s, scorers in data["seeds"].items():
                for m, r in scorers.items():
                    t = fa_test(r, level)
                    if t is None:                                   # ward label-free: test from evaluate_core
                        rejected = tests[s][m] < 0.05
                        fa = r["clean"]["false_alarms"]
                    else:
                        rejected = t["rejected"]
                        fa = t["false_alarms"]
                    for k in range(3):
                        c = r["copies"]
                        S, R = c[f"A5-S_copy{k}"]["episodes_detected"], c[f"A5-R_copy{k}"]["episodes_detected"]
                        runs += 1
                        if S >= 24 and R >= 24 and not rejected:
                            passing.append([group, m, s, k, S, R, fa])
                        for a in LOW:
                            v = c[f"{a}_copy{k}"]["episodes_detected"]
                            if v >= 24:
                                high.append({"group": group, "scorer": m, "seed": s, "copy": k, "attack": a, "detected": v,
                                             "steady_same_run": S, "false_alarms": fa, "fa_test_rejected": bool(rejected)})
        out["studies"][name] = {"runs_checked": runs, "distinct_runs": distinct, "scorers_identical_over_seeds": same_seeds,
                                "runs_meeting_full_criterion": passing,
                                "low_rate_cells_at_or_above_24": high}
    # VitalDB predictions, two readings
    design = L("results/vitaldb/design.json")["vitaldb_VA"]["attacks"]
    pred = {}
    for level, evp in (("ward", "results/vitaldb/ward/eval_VC.json"), ("bed", "results/vitaldb/bed/eval_VC.json")):
        ev = L(evp)
        for a in LOW:
            p = design[a][f"{level}_prediction"]
            primary = max((ev["seeds"]["0"][m]["copies"][f"{a}_copy0"]["episodes_detected"], m) for m in ev["seeds"]["0"])
            allr = max((ev["seeds"][s][m]["copies"][f"{a}_copy{k}"]["episodes_detected"], m, s, k)
                       for s in ev["seeds"] for m in ev["seeds"][s] for k in range(3))
            verdict = lambda best: "confirmed" if (best >= 24) == (p == "visible") else "refuted"
            pred[f"{a} {level}"] = {"prediction": p, "primary_best": primary[0], "primary_scorer": primary[1],
                                    "primary_outcome": verdict(primary[0]), "all_runs_best": allr[0],
                                    "all_runs_scorer": allr[1], "all_runs_seed": allr[2], "all_runs_copy": allr[3],
                                    "all_runs_outcome": verdict(allr[0]),
                                    "all_runs_min_of_best": min(max(ev["seeds"][s][m]["copies"][f"{a}_copy{k}"]["episodes_detected"]
                                                                    for m in ev["seeds"][s]) for s in ev["seeds"] for k in range(3))}
    out["vitaldb_predictions"] = pred
    vw = L("results/vitaldb/ward/eval_VC.json")
    knn = vw["seeds"]["0"]["kNN (k=5)"]
    out["vitaldb_ward_knn_copy1"] = {
        "note": "kNN is deterministic: the three seeds give the same run; copy 1 is one of three placements",
        "replay": knn["copies"]["A5-R_copy1"]["episodes_detected"], "steady": knn["copies"]["A5-S_copy1"]["episodes_detected"],
        "clean_false_alarms": knn["clean"]["false_alarms"], "clean_hours": knn["clean"]["hours"],
        "fa_test_tail_p": vw["calibration_test_all"]["0"]["kNN (k=5)"],
        "same_in_all_seeds": len({json.dumps(vw["seeds"][s]["kNN (k=5)"]["copies"]["A5-R_copy1"]) for s in vw["seeds"]}) == 1}
    best = {}
    for name, (evp, _, _) in STUDIES.items():
        ev = L(evp)
        best[name] = {"primary": max(ev["seeds"]["0"][m]["copies"]["A5-R_copy0"]["episodes_detected"] for m in ev["seeds"]["0"]),
                      "all_runs": max(ev["seeds"][s][m]["copies"][f"A5-R_copy{k}"]["episodes_detected"]
                                      for s in ev["seeds"] for m in ev["seeds"][s] for k in range(3))}
    out["best_label_free_replay"] = best
    Path("results/audit").mkdir(parents=True, exist_ok=True)
    Path("results/audit/criterion_check.json").write_text(json.dumps(out, indent=1))
    for n, d in out["studies"].items():
        print(n, "runs", d["runs_checked"], "distinct", d["distinct_runs"], d["scorers_identical_over_seeds"], "full criterion met:", d["runs_meeting_full_criterion"],
              "| cells >= 24:", [(h["group"], h["scorer"], h["seed"], h["copy"], h["attack"], h["detected"]) for h in d["low_rate_cells_at_or_above_24"]])
    for k, v in pred.items():
        print(k, v)
    print(out["vitaldb_ward_knn_copy1"])
    print(best)


if __name__ == "__main__":
    main()
