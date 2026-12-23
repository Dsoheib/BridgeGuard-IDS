"""Generate every result table and number macro of the paper from the committed result files.

No number in the manuscript is typed by hand: tables/*.tex and numbers.tex are written here and \\input by main.tex.
Run from the repository root:  ml_env/bin/python paper/make_tables.py
"""
import json
from pathlib import Path

OUT = Path("paper")
ATTACKS = ["A5-S", "A5-R", "A5-P", "A5-M", "A5-U", "A2"]
# Display names; the result files and frozen protocol documents keep the A2/A5-* identifiers.
NAME = {"A5-S": "Steady", "A5-R": "Replay", "A5-P": "Poisson", "A5-M": "Mimic", "A5-U": "Sparse", "A2": "Flood"}
SCORERS = ["BridgeGuard (IF rank)", "IF (raw, default)", "OCSVM", "LOF", "kNN (k=5)", "ECOD", "Rate threshold",
           "CUSUM (alert rate)", "KitNET", "LSTM-AE"]
SUP = "Supervised RF (labels)"
SHORT = {SUP: "Supervised RF", "BridgeGuard (IF rank)": "BridgeGuard", "IF (raw, default)": "IF (raw)", "kNN (k=5)": "kNN",
         "CUSUM (alert rate)": "CUSUM", "Rate threshold": "Rate rule"}


def load(p):
    return json.loads(Path(p).read_text())


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def ward_table(ev, sup=None, mark=""):
    s0 = ev["seeds"]["0"]
    rows = []
    for m in SCORERS + ([SUP] if sup else []):
        v = (sup["seeds"]["0"] if m == SUP else s0)[m]
        if m == SUP:
            rows.append("\\midrule")
        f = v["clean"]["fpr"]
        cells = []
        for a in ATTACKS:
            c = v["copies"][f"{a}_copy0"]
            chance = 30 * (1 - (1 - f) ** (c["attack_hours"] / 30))
            cells.append(f"{c['episodes_detected']} ({chance:.1f})")
        rows.append(f"{SHORT.get(m, m)}{mark if m == SUP else ''} & {v['min_attainable_p']:.4f} & {v['clean']['false_alarms']} & "
                    + " & ".join(cells) + r" \\")
    head = (r"\begin{tabular}{l r r " + "r" * len(ATTACKS) + "}\n\\toprule\n"
            r"Scorer & min $p$ & FA/" + str(ev["clean_hours"]) + " & " + " & ".join(NAME[a] for a in ATTACKS) + r" \\" + "\n\\midrule\n")
    return head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def bed_table(ev, sup=None, mark=""):
    s0 = ev["seeds"]["0"]
    rows = []
    for m in SCORERS + ([SUP] if sup else []):
        v = (sup["seeds"]["0"] if m == SUP else s0)[m]
        if m == SUP:
            rows.append("\\midrule")
        cells = [f"{v['copies'][f'{a}_copy0']['episodes_detected']} ({v['copies'][f'{a}_copy0']['chance_episodes']:.1f})"
                 for a in ATTACKS]
        cl = v["clean"]
        rows.append(f"{SHORT.get(m, m)}{mark if m == SUP else ''} & {v['min_attainable_p']:.4f} & {cl['ward_alarms']} & {pct(cl['bed_hour_fpr'], 2)} & "
                    + " & ".join(cells) + r" \\")
    hours = s0[SCORERS[0]]["clean"]["ward_hours"]
    head = (r"\begin{tabular}{l r r r " + "r" * len(ATTACKS) + "}\n\\toprule\n"
            r"Scorer & min $p$ & Ward FA/" + str(hours) + r" & Bed FPR & " + " & ".join(NAME[a] for a in ATTACKS) + r" \\" + "\n\\midrule\n")
    return head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def zones_table(man, man_d, zd, zones, vman=None, vz=None):
    rows = []
    for z in ("A", "B", "C"):
        m = man[z]
        rows.append(f"{z} & {len(zones[z]['patients'])} & {len(zones[z]['records'])} & {m['span_hours']:.1f} & "
                    f"{m['events']:,} & {m['emergencies']:,} & {m['emergencies'] / m['span_hours']:.1f}" + r" \\")
    m = man_d["D"]
    rows.append(f"D & {len(zd['patients'])} & {len(zd['records'])} & {m['span_hours']:.1f} & {m['events']:,} & "
                f"{m['emergencies']:,} & {m['emergencies'] / m['span_hours']:.1f}" + r" \\")
    if vman:
        rows.append("\\midrule")
        for z in ("VA", "VB", "VC"):
            m = vman[z]
            rows.append(f"V-{z[1]} & {len(vz[z]['subjects'])} & {len(vz[z]['cases'])} & {m['occupied_hours']:.1f} & "
                        f"{m['events']:,} & {m['emergencies']:,} & {m['emergencies'] / m['occupied_hours']:.1f}" + r" \\")
    return ("\\begin{tabular}{l r r r r r r}\n\\toprule\nZone & Patients & Records & Hours & Events & Alerts & "
            "Alerts/h \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def attacks_table(rates, cfg):
    names = list(rates["attacks"])
    mech = {"A5-S": "20 alerts, waits 300--600\\,s", "A5-R": "dev.\\ slow-poisoning timing, alert-anchored 2\\,h",
            "A5-P": f"Poisson, {cfg['a5p_rate_per_hour']}/h", "A5-M": "Zone A bed segment, alert-anchored 2\\,h",
            "A5-U": f"Poisson, {cfg['a5u_rate_per_hour']}/h", "A2": "dev.\\ flood timing, alert-anchored 2\\,h"}
    rows = []
    for a in ("A2", "A5-S", "A5-R", "A5-P", "A5-M", "A5-U"):
        key = next(k for k in names if k.startswith(a + " "))
        r = rates["attacks"][key]
        mode = cfg["mode"][a]
        w = r["ward_hour_if_added"] if mode == "add" else r["ward_hour_if_replaced"]
        rows.append(f"{NAME[a]} & {mode} & {mech[a]} & {r['injected_per_attacked_hour']['p50']:.0f} & "
                    f"{w['p50']:.0f} ({w['p95']:.0f})" + r" \\")
    return ("\\begin{tabular}{l l l r r}\n\\toprule\nAttack & Mode & Timing & Overlapped-hour count (median) & "
            "Ward hour, median (p95) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def spread_table(ward, bed):
    """Min-max over 3 seeds x 3 copies of episodes detected, A5-S and A5-R, both studies."""
    rows = []
    for m in SCORERS:
        cells = []
        for ev in (ward, bed):
            for a in ("A5-S", "A5-R"):
                v = [ev["seeds"][s][m]["copies"][f"{a}_copy{k}"]["episodes_detected"] for s in ev["seeds"] for k in range(3)]
                cells.append(f"{min(v)}--{max(v)}" if min(v) != max(v) else f"{min(v)}")
        rows.append(f"{SHORT.get(m, m)} & " + " & ".join(cells) + r" \\")
    return ("\\begin{tabular}{l rr rr}\n\\toprule\n & \\multicolumn{2}{c}{Ward study (Zone C)} & "
            "\\multicolumn{2}{c}{Bed study (Zone D)} \\\\\nScorer & Steady & Replay & Steady & Replay \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def features_table(ward_f, bed_f):
    nice = lambda f: f.replace("_", "\\_")
    allf = sorted(set(ward_f) | set(bed_f))
    rows = [f"\\texttt{{{nice(f)}}} & {'yes' if f in ward_f else '--'} & {'yes' if f in bed_f else '--'}" + r" \\"
            for f in allf]
    return ("\\begin{tabular}{l c c}\n\\toprule\nFeature & Ward study & Bed study \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def best_label_free(ev, a, level):
    s0 = ev["seeds"]["0"]
    return max((s0[m]["copies"][f"{a}_copy0"]["episodes_detected"], SHORT.get(m, m)) for m in SCORERS)


def prediction_table(design, vw, vb):
    """Section 7 of the VitalDB protocol: predictions fixed on V-A, outcome on V-C (best label-free scorer, of 30)."""
    rows = []
    for a in ("A5-S", "A5-R", "A5-P", "A5-M", "A5-U"):
        r = design["attacks"][a]
        for level, ev, med, q in (("ward", vw, r["ward_hour_median"], design["clean_ward_quantile"]),
                                  ("bed", vb, r["bed_hour_median"], design["clean_bed_quantile"])):
            pred = r[f"{level}_prediction"]
            k, who = best_label_free(ev, a, level)
            seen = k >= 24
            verdict = "confirmed" if seen == (pred == "visible") else "refuted"
            rows.append(f"{NAME[a]} & {level} & {med:.0f} & {q:.1f} & {pred} & {k} ({who}) & {verdict}" + r" \\")
    return ("\\begin{tabular}{l l r r l l l}\n\\toprule\nAttack & Level & Attacked & Clean p95 & Prediction & "
            "Best label-free & Outcome \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    ward, bed, dev = load("results/testbed/eval_zoneC.json"), load("results/perbed/eval_zoneD.json"), \
        load("results/dev/eval_zoneC.json")
    rates = load("results/testbed/zone_A_bed_rates.json")
    man, man_d = load("lockbox/testbed_manifest.json"), load("lockbox/testbed_manifest_D.json")
    zd, zones = load("lockbox/testbed_zone_D.json"), load("lockbox/testbed_zones.json")["zones"]
    smw, smb = load("results/supervised_mimic/supervised_ward.json"), load("results/supervised_mimic/supervised_bed.json")
    vw, vb = load("results/vitaldb/ward/eval_VC.json"), load("results/vitaldb/bed/eval_VC.json")
    svw, svb = load("results/vitaldb/supervised_ward.json"), load("results/vitaldb/supervised_bed.json")
    design = load("results/vitaldb/design.json")
    vman, vz = load("lockbox/vitaldb_manifest.json"), load("lockbox/vitaldb_zones.json")["zones"]
    (OUT / "tables" / "ward.tex").write_text(ward_table(ward, smw, "$^\\dagger$"))
    (OUT / "tables" / "bed.tex").write_text(bed_table(bed, smb, "$^\\dagger$"))
    (OUT / "tables" / "vdbward.tex").write_text(ward_table(vw, svw))
    (OUT / "tables" / "vdbbed.tex").write_text(bed_table(vb, svb))
    (OUT / "tables" / "prediction.tex").write_text(prediction_table(design["vitaldb_VA"], vw, vb))
    (OUT / "tables" / "zones.tex").write_text(zones_table(man, man_d, zd, zones, vman, vz))
    (OUT / "tables" / "spread.tex").write_text(spread_table(ward, bed))
    wf = load("results/testbed/selected_features.json")["selected"]
    bf = load("results/perbed/selected_features.json")["selected"]
    (OUT / "tables" / "features.tex").write_text(features_table(wf, bf))
    import yaml
    (OUT / "tables" / "attacks.tex").write_text(attacks_table(rates, yaml.safe_load(open("configs/protocol.yaml"))["testbed_inject"]))

    n = ""
    bgw = ward["seeds"]["0"]["BridgeGuard (IF rank)"]
    n += macro("WardFA", bgw["clean"]["false_alarms"]) + macro("WardHours", ward["clean_hours"])
    n += macro("WardFPR", pct(bgw["clean"]["fpr"])) + macro("WardFPRlo", pct(bgw["clean"]["fpr_ci"][0]))
    n += macro("WardFPRhi", pct(bgw["clean"]["fpr_ci"][1]))
    n += macro("WardTail", f"{ward['G2_amended']['calibration_test']['tail_p']:.3f}")
    n += macro("WardReject", ward["G2_amended"]["calibration_test"]["reject_at_or_above"])
    n += macro("WardSRecall", ward["G2"]["A5-S_recall"]) + macro("WardRRecall", ward["G2"]["A5-R_recall"])
    bgb = bed["seeds"]["0"]["BridgeGuard (IF rank)"]
    cl = bgb["clean"]
    n += macro("BedWardFA", cl["ward_alarms"]) + macro("BedWardHours", cl["ward_hours"])
    n += macro("BedWardFPR", pct(cl["ward_fpr"])) + macro("BedTail", f"{cl['ward_calibration_test']['tail_p']:.3f}")
    n += macro("BedWardFPRlo", pct(cl["ward_calibration_test"]["fpr_ci"][0]))
    n += macro("BedWardFPRhi", pct(cl["ward_calibration_test"]["fpr_ci"][1]))
    n += macro("BedReject", cl["ward_calibration_test"]["reject_at_or_above"])
    n += macro("BedHours", cl["bed_hours"]) + macro("BedFPR", pct(cl["bed_hour_fpr"], 2))
    for b, x in cl["per_slot"].items():
        n += macro(f"BedSlot{'ABCD'[int(b)]}FPR", pct(x["fpr"], 2))
    n += macro("BedSRecall", bed["G3"]["A5-S_recall"]) + macro("BedRRecall", bed["G3"]["A5-R_recall"])
    c = bgb["copies"]["A5-S_copy0"]
    n += macro("BedSAttackedHours", c["attacked_bed_hours"]) + macro("BedSChance", f"{c['chance_episodes']:.1f}")
    n += macro("BedRChance", f"{bgb['copies']['A5-R_copy0']['chance_episodes']:.1f}")
    for m, key in (("KitNET", "KitNET"), ("kNN (k=5)", "kNN"), ("OCSVM", "OCSVM")):
        n += macro(f"Bed{key}R", bed["seeds"]["0"][m]["copies"]["A5-R_copy0"]["episodes_detected"])
    a5s = next(v for k, v in rates["attacks"].items() if k.startswith("A5-S "))
    n += macro("ASOverlapMean", f"{a5s['injected_per_attacked_hour']['mean']:.2f}")
    cw = ward["seeds"]["0"]["CUSUM (alert rate)"]["copies"]["A2_copy0"]
    n += macro("WardCusumOut", cw["false_alarms_outside_episodes"]) + macro("WardCusumOutOf", cw["hours_outside_episodes"])
    n += macro("WardNFeat", len(load("results/testbed/selected_features.json")["selected"]))
    n += macro("BedNFeat", len(load("results/perbed/selected_features.json")["selected"]))
    w, b_ = rates["ward_alerts_per_hour"], rates["per_bed_alerts_per_hour"]
    n += macro("WardRateMean", f"{w['mean']:.1f}") + macro("WardRateSD", f"{w['sd']:.1f}")
    n += macro("WardRateP", f"{w['p95']:.0f}") + macro("BedRateMean", f"{b_['mean']:.1f}")
    n += macro("BedRateSD", f"{b_['sd']:.1f}") + macro("BedRateP", f"{b_['p95']:.0f}")
    bgd = dev["seeds"]["0"]["BridgeGuard (IF rank)"]
    n += macro("DevFA", bgd["clean"]["false_alarms"]) + macro("DevHours", bgd["clean"]["hours"])
    n += macro("DevRate", f'{load("results/dev/background_rate.json")["mean_alerts_per_window_hour"]:.2f}')
    for a in ATTACKS:
        n += macro("Dev" + a.replace("-", "").replace("5", "five").replace("2", "two"),  # TeX names: letters only
                   bgd["copies"][f"{a}_copy0"]["episodes_detected"])
    # VitalDB study
    bv = vw["seeds"]["0"]["BridgeGuard (IF rank)"]
    ct = vw["G2_amended"]["calibration_test"]
    n += macro("VdbWardFA", bv["clean"]["false_alarms"]) + macro("VdbWardHours", vw["clean_hours"])
    n += macro("VdbWardFPR", pct(bv["clean"]["fpr"])) + macro("VdbWardFPRlo", pct(bv["clean"]["fpr_ci"][0]))
    n += macro("VdbWardFPRhi", pct(bv["clean"]["fpr_ci"][1])) + macro("VdbWardTail", f"{ct['tail_p']:.3f}")
    n += macro("VdbWardReject", ct["reject_at_or_above"])
    n += macro("VdbWardS", vw["G2"]["A5-S_recall"]) + macro("VdbWardR", vw["G2"]["A5-R_recall"])
    cb = vb["seeds"]["0"]["BridgeGuard (IF rank)"]["clean"]
    n += macro("VdbBedWardFA", cb["ward_alarms"]) + macro("VdbBedWardHours", cb["ward_hours"])
    n += macro("VdbBedTail", f"{cb['ward_calibration_test']['tail_p']:.3f}")
    n += macro("VdbBedReject", cb["ward_calibration_test"]["reject_at_or_above"])
    n += macro("VdbBedHours", cb["bed_hours"])
    n += macro("VdbBedS", vb["gate"]["A5-S_recall"]) + macro("VdbBedR", vb["gate"]["A5-R_recall"])
    for lv, ev, key in (("Ward", vw, "W"), ("Bed", vb, "B")):
        for a, t in (("A5-S", "S"), ("A5-R", "R")):
            k, who = best_label_free(ev, a, lv)
            n += macro(f"VdbBest{key}{t}", k) + macro(f"VdbBest{key}{t}Who", who)
            v = [ev["seeds"][s]["BridgeGuard (IF rank)"]["copies"][f"{a}_copy{c}"]["episodes_detected"]
                 for s in ev["seeds"] for c in range(3)]
            n += macro(f"VdbSpread{key}{t}", f"{min(v)}--{max(v)}")
    d = design["vitaldb_VA"]
    n += macro("VdbRateMean", f"{d['ward_alerts_per_hour']['mean']:.1f}") + macro("VdbRateP", f"{d['clean_ward_quantile']:.0f}")
    n += macro("VdbBedRateMean", f"{d['per_bed_mean']:.1f}") + macro("VdbBedRateP", f"{d['clean_bed_quantile']:.0f}")
    n += macro("VdbPoisson", f"{d['poisson_rate_per_hour']:.2f}")
    n += macro("VdbSubjects", sum(len(vz[z]["subjects"]) for z in vz)) + macro("VdbCases", sum(len(vz[z]["cases"]) for z in vz))
    zl = load("lockbox/vitaldb_zones.json")
    n += macro("VdbEligible", f"{zl['eligible_cases']:,}")
    for nm, ev in (("SupVdbWard", svw), ("SupVdbBed", svb), ("SupMimWard", smw), ("SupMimBed", smb)):
        x = ev["seeds"]["0"][SUP]
        n += macro(nm + "S", x["copies"]["A5-S_copy0"]["episodes_detected"])
        n += macro(nm + "R", x["copies"]["A5-R_copy0"]["episodes_detected"])
        cl = x["clean"]
        if "false_alarms" in cl:
            n += macro(nm + "FA", cl["false_alarms"]) + macro(nm + "Hours", cl["hours"])
            n += macro(nm + "Reject", cl["calibration_test"]["reject_at_or_above"])
        else:
            n += macro(nm + "FA", cl["ward_alarms"]) + macro(nm + "Hours", cl["ward_hours"])
    for nm, f in (("Mim", "results/mqtt_check/replay_mimic_A.json"), ("Vdb", "results/mqtt_check/replay_vitaldb_VA.json")):
        r = load(f)
        n += macro(f"Mqtt{nm}Msgs", f"{r['messages_sent']:,}") + macro(f"Mqtt{nm}Lost", r["messages_lost"])
        n += macro(f"Mqtt{nm}Lat", f"{r['latency_ms']['50']:.0f}") + macro(f"Mqtt{nm}LatHi", f"{r['latency_ms']['99']:.0f}")
        n += macro(f"Mqtt{nm}Diff", f"{r['max_rel_diff']:.0e}".replace("e-0", "\\times10^{-") + "}")
    (OUT / "numbers.tex").write_text("% generated by make_tables.py from committed result files; do not edit\n" + n)
    print(n)


if __name__ == "__main__":
    main()
