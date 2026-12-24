"""Generate every result table and number macro of the paper from the committed result files.

No number in the manuscript is typed by hand: tables/*.tex and numbers.tex are written here and \\input by main.tex.
Run from the repository root:  python paper/make_tables.py
"""
import json
from pathlib import Path

from scipy.stats import binom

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


def tail3(t):
    """Exact one-sided binomial tail P(X >= k | n, 0.05) from the counts (the stored tail_p is rounded)."""
    return f"{binom.sf(t['false_alarms'] - 1, t['hours'], 0.05):.3f}"


WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def word(k, cap=False):
    """Counts below eleven as words in running text (journal style); larger counts as digits."""
    w = WORDS[int(k)] if int(k) <= 10 else str(int(k))
    return w[0].upper() + w[1:] if cap else w


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def exact_chance(study):
    cells = json.loads(Path("results/audit/above_chance.json").read_text())["studies"][study]["cells"]
    return {(c["scorer"], c["attack"]): c["chance"] for c in cells}


def ward_table(ev, sup=None, mark="", exact=None):
    """exact: per-episode chance levels {(scorer, attack): chance} from results/audit/above_chance.json, used where present;
    other cells (floods, the forest) use the mean episode overlap."""
    s0 = ev["seeds"]["0"]
    rows = []
    for m in SCORERS + ([SUP] if sup else []):
        v = (sup["seeds"]["0"] if m == SUP else s0)[m]
        if m == SUP:
            rows.append("\\midrule")
        f = v["clean"]["false_alarms"] / v["clean"]["hours"]
        cells = []
        for a in ATTACKS:
            c = v["copies"][f"{a}_copy0"]
            chance = (exact or {}).get((m, a), 30 * (1 - (1 - f) ** (c["attack_hours"] / 30)))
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
    v = {SHORT.get(m, m): s0[m]["copies"][f"{a}_copy0"]["episodes_detected"] for m in SCORERS}
    k = max(v.values())
    return k, ", ".join(sorted(w for w, x in v.items() if x == k))         # every scorer that ties for best


def prediction_table(design, vw, vb):
    """Section 7 of the VitalDB protocol: predictions fixed on V-A, outcome on V-C under two readings (the protocol did
    not state which runs the prediction covers): seed 0, copy 0, where the gates are fixed, and all seeds and copies."""
    rows = []
    for a in ("A5-S", "A5-R", "A5-P", "A5-M", "A5-U"):
        r = design["attacks"][a]
        for level, ev, med, q in (("ward", vw, r["ward_hour_median"], design["clean_ward_quantile"]),
                                  ("bed", vb, r["bed_hour_median"], design["clean_bed_quantile"])):
            pred = r[f"{level}_prediction"]
            k, who = best_label_free(ev, a, level)
            best = [max(ev["seeds"][s][m]["copies"][f"{a}_copy{c}"]["episodes_detected"] for m in SCORERS)
                    for s in ev["seeds"] for c in range(3)]
            verdict = lambda x: "confirmed" if (x >= 24) == (pred == "visible") else "refuted"
            rng = f"{min(best)}--{max(best)}" if min(best) != max(best) else f"{min(best)}"
            rows.append(f"{NAME[a]} & {level} & {med:.0f} & {q:.1f} & {pred} & {k} ({who}) & {rng} & "
                        f"{verdict(k)} & {verdict(max(best))}" + r" \\")
    return ("\\begin{tabular}{l l r r l l r l l}\n\\toprule\n & & & & & \\multicolumn{2}{c}{Best label-free} & "
            "\\multicolumn{2}{c}{Outcome} \\\\\nAttack & Level & Attacked & Clean p95 & Prediction & Seed 0, copy 0 & "
            "All runs & Seed 0, copy 0 & All runs \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def transfer_table(ft, lo):
    """Exploratory): the forest on attacks it did or did not see in training; calibration-zone test."""
    rows = []
    for key, lab in (("mimic ward", "MIMIC-III, ward"), ("mimic bed", "MIMIC-III, bed"), ("vitaldb ward", "VitalDB, ward"),
                     ("vitaldb bed", "VitalDB, bed")):
        t, l = ft[key]["trained"], lo[key]["trained"]
        cell = lambda c: f"{c['detected']} ({c['chance']:.1f})"
        others = [(t[a]["tested"]["A5-S"]["detected"], t[a]["tested"]["A5-S"]["chance"], NAME[a]) for a in ATTACKS if a != "A5-S"]
        best = max(others)
        rej = lambda tab: sum(r["false_alarms"]["test"]["rejected"] for r in tab.values())
        rows.append(f"{lab} & {cell(t['A5-S']['tested']['A5-S'])} & {best[0]} ({best[1]:.1f}, {best[2]}) & "
                    f"{cell(l['A5-S']['tested']['A5-S'])} & {cell(t['A5-M']['tested']['A5-M'])} & "
                    f"{rej(t)}/6, {rej(l)}/6" + r" \\")
    return ("\\begin{tabular}{l r r r r r}\n\\toprule\n & \\multicolumn{3}{c}{Steady detected when the forest is trained on} & "
            "Mimic & FA test \\\\\nSource, level & Steady & best single other & the other five & on Mimic & rejected \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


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
    (OUT / "tables" / "ward.tex").write_text(ward_table(ward, smw, "$^\\dagger$", exact_chance("MIMIC ward (Zone C)")))
    (OUT / "tables" / "bed.tex").write_text(bed_table(bed, smb, "$^\\dagger$"))
    (OUT / "tables" / "vdbward.tex").write_text(ward_table(vw, svw, exact=exact_chance("VitalDB ward (V-C)")))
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
    n += macro("WardFPR", pct(bgw["clean"]["false_alarms"] / bgw["clean"]["hours"])) + macro("WardFPRlo", pct(bgw["clean"]["fpr_ci"][0]))
    n += macro("WardFPRhi", pct(bgw["clean"]["fpr_ci"][1]))
    n += macro("WardTail", tail3(ward['G2_amended']['calibration_test']))
    n += macro("WardReject", ward["G2_amended"]["calibration_test"]["reject_at_or_above"])
    n += macro("WardSRecall", ward["G2"]["A5-S_recall"]) + macro("WardRRecall", ward["G2"]["A5-R_recall"])
    bgb = bed["seeds"]["0"]["BridgeGuard (IF rank)"]
    cl = bgb["clean"]
    n += macro("BedWardFA", cl["ward_alarms"]) + macro("BedWardHours", cl["ward_hours"])
    n += macro("BedWardFPR", pct(cl["ward_fpr"])) + macro("BedTail", tail3(cl['ward_calibration_test']))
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
    n += macro("BedRateDay", f"{24 * b_['mean']:.0f}")   # clean alerts per bed-day, Zone A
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
    n += macro("VdbWardFPR", pct(bv["clean"]["false_alarms"] / bv["clean"]["hours"])) + macro("VdbWardFPRlo", pct(bv["clean"]["fpr_ci"][0]))
    n += macro("VdbWardFPRhi", pct(bv["clean"]["fpr_ci"][1])) + macro("VdbWardTail", tail3(ct))
    n += macro("VdbWardReject", ct["reject_at_or_above"])
    n += macro("VdbWardS", vw["G2"]["A5-S_recall"]) + macro("VdbWardR", vw["G2"]["A5-R_recall"])
    cb = vb["seeds"]["0"]["BridgeGuard (IF rank)"]["clean"]
    n += macro("VdbBedWardFA", cb["ward_alarms"]) + macro("VdbBedWardHours", cb["ward_hours"])
    n += macro("VdbBedTail", tail3(cb['ward_calibration_test']))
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
    # Results formerly typed by hand, and the audit results
    studies = {"Ward": ward, "Bed": bed, "VdbW": vw, "VdbB": vb}
    allc = lambda ev, a: [ev["seeds"][s][m]["copies"][f"{a}_copy{k}"]["episodes_detected"]
                          for s in ev["seeds"] for m in ev["seeds"][s] for k in range(3)]
    n += macro("BestReplayPrimary", max(ev["seeds"]["0"][m]["copies"]["A5-R_copy0"]["episodes_detected"]
                                        for ev in studies.values() for m in SCORERS))
    n += macro("BestReplayAll", max(max(allc(ev, "A5-R")) for ev in studies.values()))
    crit = load("results/audit/criterion_check.json")
    n += macro("RunsChecked", sum(d["runs_checked"] for d in crit["studies"].values()))
    n += macro("VdbWardFloodMin", min(allc(vw, "A2")))
    n += macro("LofMimBedRMax", max(bed["seeds"][x]["LOF"]["copies"][f"A5-R_copy{k}"]["episodes_detected"]
                                    for x in bed["seeds"] for k in range(3)))
    n += macro("RunsDistinct", sum(d["distinct_runs"] for d in crit["studies"].values()))
    same = {frozenset(d["scorers_identical_over_seeds"]) for d in crit["studies"].values()}
    assert len(same) == 1
    n += macro("NSeedFree", len(next(iter(same))))
    n += macro("RunsMeeting", sum(len(d["runs_meeting_full_criterion"]) for d in crit["studies"].values()))
    kn = crit["vitaldb_ward_knn_copy1"]
    n += macro("KnnPlacementR", kn["replay"]) + macro("KnnPlacementS", kn["steady"])
    n += macro("KnnPlacementFA", kn["clean_false_alarms"]) + macro("KnnPlacementHours", kn["clean_hours"])
    n += macro("KnnPlacementTail", tail3({"false_alarms": kn["clean_false_alarms"], "hours": kn["clean_hours"]}))
    s0 = lambda ev, m, a, k=0: ev["seeds"]["0"][m]["copies"][f"{a}_copy{k}"]
    n += macro("WardLOFFA", ward["seeds"]["0"]["LOF"]["clean"]["false_alarms"])
    n += macro("BedKitNETFA", bed["seeds"]["0"]["KitNET"]["clean"]["ward_alarms"])
    wr = best_label_free(ward, "A5-R", "ward")
    n += macro("WardBestR", wr[0]) + macro("WardBestRWho", wr[1])
    n += macro("BedKitNETP", s0(bed, "KitNET", "A5-P")["episodes_detected"])
    n += macro("BedKitNETPChance", f"{s0(bed, 'KitNET', 'A5-P')['chance_episodes']:.1f}")
    n += macro("BedLSTMFloodPrimary", s0(bed, "LSTM-AE", "A2")["episodes_detected"])
    n += macro("FloodMinMimic", min(min(allc(ward, "A2")), min(allc(bed, "A2"))))
    cb_ = s0(bed, "CUSUM (alert rate)", "A2")
    n += macro("BedCusumOut", cb_["other_bed_hour_alarms"]) + macro("BedCusumFollow", cb_["following_bed_hours"])
    sel = load("results/testbed/selected_features.json")["report"]["consecutive_emergency_count"]
    n += macro("WardAlertShare", f"{100 * (1 - sel['nonmode_share']):.1f}")
    n += macro("DevMinP", f"{bgd['min_attainable_p']:.3f}")
    vflood = [s0(e, m, "A2")["episodes_detected"] for e in (vw, vb) for m in SCORERS
              if not (e is vb and m in ("LOF", "LSTM-AE"))]
    n += macro("VdbFloodLo", min(vflood)) + macro("VdbFloodHi", max(vflood))
    fl_all = [e["seeds"][x][m]["copies"][f"A2_copy{k}"]["episodes_detected"] for e in (ward, bed, vw, vb)
              for x in e["seeds"] for m in SCORERS for k in range(3) if not (e is vb and m in ("LOF", "LSTM-AE"))]
    n += macro("FloodMinAll", min(fl_all))
    vl = [vb["seeds"][s]["LSTM-AE"]["copies"][f"A2_copy{k}"]["episodes_detected"] for s in vb["seeds"] for k in range(3)]
    n += macro("VdbLSTMFlood", s0(vb, "LSTM-AE", "A2")["episodes_detected"]) + macro("VdbLSTMFloodRange", f"{min(vl)}--{max(vl)}")
    n += macro("VdbLOFFlood", s0(vb, "LOF", "A2")["episodes_detected"])
    n += macro("VdbLSTMScored", f"{100 * vb['seeds']['0']['LSTM-AE']['scored_share_B']:.0f}")
    n += macro("MimLSTMScored", f"{100 * bed['seeds']['0']['LSTM-AE']['scored_share_B']:.0f}")
    n += macro("VdbBedNFeat", len(load("results/vitaldb/bed/selected_features.json")["selected"]))
    tb_rates = [man[z]["emergencies"] / man[z]["span_hours"] for z in "ABC"] + [man_d["D"]["emergencies"] / man_d["D"]["span_hours"]]
    n += macro("TestbedRateLo", f"{min(tb_rates):.0f}") + macro("TestbedRateHi", f"{max(tb_rates):.0f}")
    meas = load("testbed/measurements_50patients.json")
    n += macro("MeasPatients", meas["patients"]) + macro("MeasRecords", meas["fs_counts"]["1.0"])
    for sg, key in (("HR", "MeasHR"), ("SpO2", "MeasSpO"), ("RESP", "MeasResp")):
        n += macro(key, f"{meas['by_rate']['1.0'][sg]['median_s_between_changes']:g}")
    smp = load("results/vitaldb/sampling_interval.json")
    n += macro("VdbSampling", f"{smp['HR']['median_of_case_medians_s']:g}")
    n += macro("VdbSamplingShare", f"{100 * min(smp[k]['share_of_gaps_within_0.1_s_of_2_s'] for k in ('HR', 'SpO2', 'RESP')):.1f}")
    import numpy as _np
    from math import floor, log10
    sci = lambda x: f"{x / 10 ** floor(log10(x)):.1f}\\times10^{{{floor(log10(x))}}}"
    dg = load("results/audit/scorer_diagnostics.json")
    lv, lm = dg["LOF_per_bed"]["VitalDB"], dg["LOF_per_bed"]["MIMIC-III"]
    n += macro("LofFitHours", f"{lv['fit_bed_hours']:,}") + macro("LofDupHours", f"{lv['fit_hours_in_groups_larger_than_k']:,}")
    n += macro("LofDupGroups", lv["groups_larger_than_k"]) + macro("LofLargest", lv["largest_group_of_identical_fit_hours"])
    n += macro("LofCalMax", sci(lv["calibration_score"]["max"])) + macro("LofThr", sci(lv["alarm_threshold_score"]))
    n += macro("LofAbove", f"{100 * lv['share_of_calibration_scores_above_1e3']:.1f}")
    n += macro("LofCalMedian", f"{lv['calibration_score']['50']:.1f}") + macro("LofThrMimic", f"{lm['alarm_threshold_score']:.1f}")
    cu = dg["CUSUM"]
    for key, nm in (("MIMIC-III ward", "CusumMimW"), ("MIMIC-III bed", "CusumMimB"), ("VitalDB ward", "CusumVdbW"),
                    ("VitalDB bed", "CusumVdbB")):
        n += macro(nm + "Thr", f"{cu[key]['alarm_threshold_statistic']:.1f}")
        st_ = cu[key]['statistic_added_per_attacked_hour_median']['A5-S']
        n += macro(nm + "Steady", f"{st_:.2f}") + macro(nm + "Net", f"{st_ - 0.5:.2f}")   # 0.5 = CUSUM drift
        h = cu[key]["attacked_hours_needed_from_zero_at_median_rate"]["A5-S"]
        n += macro(nm + "Hours", f"{h:,.0f}" if isinstance(h, (int, float)) else "--")
    # Exploratory analyses and diagnostics
    st = [(s0(ev, m, "A5-S")["episodes_detected"], SHORT.get(m, m), nm) for nm, ev in studies.items() for m in SCORERS]
    best_s = max(st)
    n += macro("SteadyMaxPrimary", best_s[0]) + macro("SteadyMaxPrimaryWho", best_s[1])
    n += macro("SteadyMaxAll", max(max(allc(ev, "A5-S")) for ev in studies.values()))
    ac = load("results/audit/above_chance.json")["studies"]
    for key, nm in (("MIMIC ward (Zone C)", "Ward"), ("MIMIC bed (Zone D)", "Bed"), ("VitalDB ward (V-C)", "VdbW"),
                    ("VitalDB bed (V-C)", "VdbB")):
        cells = ac[key]["cells"]
        n += macro(f"AboveR{nm}", sum(c["above_chance"] for c in cells if c["attack"] == "A5-R"))
        n += macro(f"AboveS{nm}", sum(c["above_chance"] for c in cells if c["attack"] == "A5-S"))
    bgr = next(c for c in ac["MIMIC ward (Zone C)"]["cells"] if c["scorer"] == "BridgeGuard (IF rank)" and c["attack"] == "A5-R")
    n += macro("WardBGHolm", f"{bgr['holm_p']:.3f}")
    rs = next(c for c in ac["VitalDB ward (V-C)"]["cells"] if c["scorer"] == "Rate threshold" and c["attack"] == "A5-S")
    n += macro("VdbRateSteady", rs["detected"]) + macro("VdbRateSteadyChance", f"{rs['chance']:.1f}")
    ks = next(c for c in ac["VitalDB bed (V-C)"]["cells"] if c["scorer"] == "KitNET" and c["attack"] == "A5-S")
    n += macro("VdbKitSteady", ks["detected"]) + macro("VdbKitSteadyChance", f"{ks['chance']:.1f}")
    lm = dg["LOF_per_bed"]["MIMIC-III"]
    n += macro("LofFitHoursMim", f"{lm['fit_bed_hours']:,}") + macro("LofDupHoursMim", lm["fit_hours_in_groups_larger_than_k"])
    n += macro("LofDupGroupsMim", lm["groups_larger_than_k"]) + macro("LofLargestMim", lm["largest_group_of_identical_fit_hours"])
    n += macro("LofAboveMim", f"{100 * lm['share_of_calibration_scores_above_1e3']:.1f}")
    from scipy.stats import binom
    ct = ward["G2_amended"]["calibration_test"]
    n += macro("PowerRate", "7.6") + macro("PowerWard", f"{100 * binom.sf(ct['reject_at_or_above'] - 1, ward['clean_hours'], 0.076):.0f}")
    p1, p2 = load("results/study3_pilot/real_alarm_check_v1.json"), load("results/study3_pilot/real_alarm_check_v2.json")
    by = p2["by_alarm"].values()
    n += macro("PilotPatients", len(p2["per_patient"])) + macro("PilotGenuine", f"{100 * p2['mean'][0]:.0f}")
    n += macro("PilotForgedRejected", f"{100 * (1 - p2['mean'][1]):.0f}")
    n += macro("PilotVoneGenuine", f"{100 * p1['mean'][1]:.0f}") + macro("PilotVoneTest", len(p1["test"]))
    n += macro("PilotAlarms", f"{sum(sum(x.values()) for x in by):,}") + macro("PilotNoSignal", sum(x["not_recorded"] for x in by))
    fa_all = load("results/audit/forest_all_attacks.json")
    m_b = fa_all["VitalDB bed (V-C)"]["cells_seed0_copy0"]["A5-M"]
    n += macro("SupVdbBedM", m_b["detected"]) + macro("SupVdbBedMChance", f"{m_b['chance']:.1f}")
    n += macro("SupVdbBedMP", f"{binom.sf(m_b['detected'] - 1, 30, m_b['chance'] / 30):.3f}")
    rng = lambda xs: f"{min(xs)}" if min(xs) == max(xs) else f"{min(xs)}--{max(xs)}"
    n += macro("SupVdbBedSRange", rng(fa_all["VitalDB bed (V-C)"]["cells_seed0_copy0"]["A5-S"]["all_runs"]))
    n += macro("SupMimBedSRange", rng(fa_all["MIMIC bed (Zone D)"]["cells_seed0_copy0"]["A5-S"]["all_runs"]))
    n += macro("PilotRepairs", len(p2["steps"]) - 1)
    sw = load("results/audit/steady_sweep.json")
    rates, rejected = sw["rates_per_hour"], 0
    for key, nm in (("mimic ward", "MimW"), ("mimic bed", "MimB"), ("vitaldb ward", "VdbW"), ("vitaldb bed", "VdbB")):
        t = sw["tables"][key]
        rr = [t["Rate threshold"]["rates"][str(r)]["detected"] for r in rates]
        # onset: lowest rate from which the rate rule stays at 24 or more at every higher rate
        onset = next((r for i, r in enumerate(rates) if all(x >= 24 for x in rr[i:])), None)
        n += macro(f"SweepOnset{nm}", onset if onset else "none")
        n += macro(f"SweepRate{nm}", rr[rates.index(onset)] if onset else 0)
        n += macro(f"SweepEight{nm}", rr[rates.index(8)])
        others = sorted(SHORT.get(m, m) for m in t if m != "Rate threshold" and onset
                        and t[m]["rates"][str(onset)]["detected"] >= 24)
        n += macro(f"SweepOthers{nm}", ", ".join(others) if others else "none")
        for m in t:
            fa = t[m]["clean_calibration_zone"]
            k, h = fa.get("false_alarms", fa.get("ward_alarms")), fa.get("hours", fa.get("ward_hours"))
            rejected += binom.sf(k - 1, h, 0.05) <= 0.05
    n += macro("SweepRejected", int(rejected))
    n += macro("SweepRejectedW", word(rejected))
    rt = load("results/audit/rate_thresholds.json")["thresholds"]
    for key, nm in (("MIMIC-III ward", "MimW"), ("MIMIC-III bed", "MimB"), ("VitalDB ward", "VdbW"), ("VitalDB bed", "VdbB")):
        n += macro(f"RateThr{nm}", f"{rt[key]['alerts_per_hour']:.0f}")
    steady = 3600 / 450                     # Steady: one alert per mean wait of 450 s (waits 300-600 s), 8 per hour
    bed_mim = load("results/testbed/zone_A_bed_rates.json")
    vdb_bed = load("results/vitaldb/design.json")["vitaldb_VA"]
    n += macro("SteadyPerHour", f"{steady:.0f}")
    n += macro("SteadyRatioMim", f"{steady / bed_mim['per_bed_alerts_per_hour']['mean']:.1f}")
    n += macro("SteadyRatioVdb", f"{steady / vdb_bed['per_bed_mean']:.1f}")
    best_ch = [max(sw["tables"][k].values(), key=lambda v: v["rates"][str(r)]["detected"])["rates"][str(r)]["chance"]
               for k in sw["tables"] for r in rates]
    n += macro("SweepChanceMax", f"{max(best_ch):.1f}")      # largest chance level among the plotted best cells
    n += macro("VdbBedSteadyMaxAll", max(allc(vb, "A5-S")))
    n += macro("SupVdbBedRRange", rng(fa_all["VitalDB bed (V-C)"]["cells_seed0_copy0"]["A5-R"]["all_runs"]))
    mp = load("results/audit/mimic_power.json")["studies"].values()
    n += macro("MimPowLo", f"{100 * min(x['rate_for_80pct_power'] for x in mp):.0f}")
    n += macro("MimPowHi", f"{100 * max(x['rate_for_80pct_power'] for x in mp):.0f}")
    n += macro("CritRecall", f"{binom.ppf(0.05, 30, 0.9):.0f}")   # 5th percentile of the count at a true recall of 90%
    ft, lo = load("results/audit/forest_transfer.json")["tables"], load("results/audit/forest_leave_one_out.json")["tables"]
    for key, nm in (("mimic ward", "MimW"), ("mimic bed", "MimB"), ("vitaldb ward", "VdbW"), ("vitaldb bed", "VdbB")):
        c = lo[key]["trained"]["A5-S"]["tested"]["A5-S"]
        n += macro(f"Loo{nm}S", c["detected"]) + macro(f"Loo{nm}SChance", f"{c['chance']:.1f}")
        n += macro(f"Loo{nm}SHolm", f"{c['holm_p_offdiag']:.3f}")
        n += macro(f"Loo{nm}Flood", lo[key]["trained"]["A2"]["tested"]["A2"]["detected"])
        d = ft[key]["trained"]["A5-S"]["tested"]["A5-S"]
        n += macro(f"Single{nm}S", d["detected"]) + macro(f"Single{nm}SChance", f"{d['chance']:.1f}")
        rej = lambda t: sum(r["false_alarms"]["test"]["rejected"] for r in t["trained"].values())
        n += macro(f"Rej{nm}Single", rej(ft[key])) + macro(f"Rej{nm}Loo", rej(lo[key]))
    (OUT / "tables" / "transfer.tex").write_text(transfer_table(ft, lo))
    import re
    for nm in ("NSeedFree", "PilotRepairs", "AboveRWard", "AboveRBed", "AboveRVdbW", "AboveRVdbB", "RejMimWSingle",
               "RejMimBSingle", "RejMimWLoo", "RunsMeeting"):          # word forms for counts in running text
        v = re.search(r"\\newcommand\{\\" + nm + r"\}\{(\d+)\}", n).group(1)
        n += macro(nm + "W", word(v)) + macro(nm + "Wc", word(v, cap=True))
    (OUT / "numbers.tex").write_text("% generated by make_tables.py from committed result files; do not edit\n" + n)
    print(n)


if __name__ == "__main__":
    main()
