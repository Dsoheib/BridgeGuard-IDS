"""Exploratory, design note protocol/FOREST_TRANSFER_DESIGN.md): the forest on attacks it never saw.

Train on the fitting zone (one attack at a time), threshold on held-out fitting hours, test on the calibration zone
injected with each of the six attacks. MIMIC-III: A -> B. VitalDB: V-A -> V-B. Both levels. Nothing reads C, D or V-C.
Writes results/audit/forest_transfer.json.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
sys.path.insert(0, str(ROOT / "vitaldb"))
import perbed as PBR  # noqa: E402
import run as V  # noqa: E402
from bridgeguard import evaluate as E  # noqa: E402
from bridgeguard.supervised import SupervisedRF  # noqa: E402

ATT = V.ATTACKS
L = lambda p: json.loads(Path(p).read_text())
SEEDS = {("mimic", "ward"): 2034, ("mimic", "bed"): 2035, ("vitaldb", "ward"): 2036, ("vitaldb", "bed"): 2037}
OUT = {"mimic": Path("testbed_data/transfer"), "vitaldb": Path("vitaldb_data/transfer")}


def test_copies(cfg, source, level):
    """One injected copy of the calibration zone per attack, windowed; cached."""
    s = V.SOURCES[source]
    c1 = copy.deepcopy(cfg)
    c1["testbed_inject"]["copies"] = 1
    events = Path(str(s["events"]).format(s["B"]))
    pool = Path(str(s["events"]).format(s["A"]))
    inj, win = OUT[source] / f"injected_{level}", OUT[source] / f"windows_{level}"
    if not (inj / "episodes.json").exists():
        c = V.inject_cfg(c1, SEEDS[(source, level)], source)
        c["copies"] = 1
        V.make_injections(c1, events, pool, c, level, 4, inj, OUT[source] / f"injections_{level}.json")
    names = [f"{a}_copy0" for a in ATT]
    want = [win / (f"B_{n}.csv" if level == "ward" else f"B_{n}_hours.csv") for n in names]
    if not all(p.exists() for p in want):
        V.make_copies(c1, events, V.grid(cfg, s["manifest"], s["B"]), inj, level, 4, win, "B")
    return inj, win


def cut_hour(cfg, source):
    s = V.SOURCES[source]
    A = pd.read_csv(s["ww"] / f"zone_{s['A']}_hours.csv")
    return int(A["hour_index"].iloc[int(len(A) * (1 - cfg["detector"]["holdout_frac"]))])


def attacked(h, ep, level):
    st, en = h["window_start_time"].values, h["window_end_time"].values
    on = np.zeros(len(h), bool)
    for _, r in ep.iterrows():
        m = (st <= np.datetime64(pd.Timestamp(r["end"]))) & (en > np.datetime64(pd.Timestamp(r["start"])))
        if level == "bed":
            m &= h["bed"].values == r["bed"]
        on |= m
    return on


def run(cfg, source, level, mode="single"):
    s = V.SOURCES[source]
    alpha = cfg["detector"]["alpha"] / (4 if level == "bed" else 1)
    feats = json.loads(s[f"{level}_features"].read_text())["selected"]
    base = s["ww"] if level == "ward" else s["bw"]
    A = V.load_hours(base / f"zone_{s['A']}_hours.csv")
    B = V.load_hours(base / f"zone_{s['B']}_hours.csv")
    cut = cut_hour(cfg, source)
    fitA, held = A[A["hour_index"] < cut], A[A["hour_index"] >= cut]
    # training copies (existing supervised injections into the fitting zone)
    sup_inj, sup_win = s["sup_dir"] / f"injected_{level}", s["sup_dir"] / f"windows_{level}"
    tr_eps = pd.DataFrame(L(sup_inj / "episodes.json"))
    pos = {}
    for a in ATT:
        parts = []
        for k in range(3):
            ep = tr_eps[(tr_eps["attack"] == a) & (tr_eps["copy"] == k)]
            if level == "ward":
                h = E.at_starts(pd.read_csv(sup_win / f"A_{a}_copy{k}.csv"), A)
            else:
                h = PBR.at_bed_starts(pd.read_csv(sup_win / f"A_{a}_copy{k}_hours.csv"), A)
            on = attacked(h, ep, level) & (h["hour_index"].values < cut)
            parts.append(h[on][list(A.columns)])
        pos[a] = pd.concat(parts, ignore_index=True)
    # test copies on the calibration zone
    inj, win = test_copies(cfg, source, level)
    te_eps = pd.DataFrame(L(inj / "episodes.json"))
    tests = {}
    for a in ATT:
        ep = te_eps[(te_eps["attack"] == a) & (te_eps["copy"] == 0)]
        if level == "ward":
            h = E.at_starts(pd.read_csv(win / f"B_{a}_copy0.csv"), B)
        else:
            h = PBR.at_bed_starts(pd.read_csv(win / f"B_{a}_copy0_hours.csv"), B)
        tests[a] = (h, ep)
    rf = cfg["vitaldb"]["supervised_rf"]
    res = {"source": source, "level": level, "alpha": alpha, "cut_hour_index": cut, "fit_clean_hours": len(fitA),
           "held_out_clean_hours": len(held), "calibration_zone_clean_hours": len(B), "trained": {}}
    for t in ATT:
        P = pos[t] if mode == "single" else pd.concat([pos[a] for a in ATT if a != t], ignore_index=True)
        X = pd.concat([fitA[list(A.columns)], P], ignore_index=True)
        y = np.r_[np.zeros(len(fitA), int), np.ones(len(P), int)]
        m = SupervisedRF(feats, cfg["select"]["impute"], 0, rf["n_estimators"], rf["class_weight"]).fit(X, y)
        cal = m.score(held)
        pc = E.pvalues(m.score(B), cal)
        if level == "ward":
            k_fa, n_fa = int((pc <= alpha).sum()), len(pc)
            fa = {"false_alarms": k_fa, "hours": n_fa,
                  "test": E.calibration_test(k_fa, n_fa, alpha, cfg["detector"]["g2_fa_test_level"])}
            fpr = k_fa / n_fa
        else:
            bm = PBR.bed_metrics(pc, B, cfg["detector"]["alpha"], 4, cfg["detector"]["g2_fa_test_level"])
            fa = {"ward_alarms": bm["ward_alarms"], "ward_hours": bm["ward_hours"], "bed_hour_fpr": bm["bed_hour_fpr"],
                  "test": bm["ward_calibration_test"]}
            fpr = bm["bed_hour_fpr"]
        cells = {}
        for a, (h, ep) in tests.items():
            p = E.pvalues(m.score(h), cal)
            if level == "ward":
                eoh = E.episode_of_hour(h, ep)
                det = len({int(x) for x in eoh[(p <= alpha) & (eoh >= 0)]})
                n_e = pd.Series(eoh[eoh >= 0]).value_counts().reindex(ep["episode"].values, fill_value=0).values
                chance = float(sum(1 - (1 - fpr) ** n for n in n_e))
            else:
                cm = PBR.copy_bed_metrics(p, h, ep, alpha, fpr, 40)
                det, chance = cm["episodes_detected"], cm["chance_episodes"]
            pv = float(binom.sf(det - 1, 30, min(chance / 30, 1.0))) if det > 0 else 1.0
            cells[a] = {"detected": det, "chance": round(chance, 2), "p_above_chance": pv}
        res["trained"][t] = {"positive_training_hours": len(P), "false_alarms": fa, "tested": cells}
    # Holm over the 30 off-diagonal cells (single) or the six left-out cells (loo: row t = trained without t)
    off = [(t, a) for t in ATT for a in ATT if t != a] if mode == "single" else [(t, t) for t in ATT]
    ps = sorted((res["trained"][t]["tested"][a]["p_above_chance"], t, a) for t, a in off)
    m_ = len(ps)
    running = 0.0
    for i, (p, t, a) in enumerate(ps):
        running = max(running, min(1.0, (m_ - i) * p))
        res["trained"][t]["tested"][a]["holm_p_offdiag"] = running
    return res


def main():
    cfg = yaml.safe_load(open("configs/protocol.yaml"))
    mode = sys.argv[1] if len(sys.argv) > 1 else "single"
    design = "protocol/FOREST_TRANSFER_DESIGN.md" if mode == "single" else "protocol/FOREST_LEAVE_ONE_OUT_DESIGN.md"
    target = "results/audit/forest_transfer.json" if mode == "single" else "results/audit/forest_leave_one_out.json"
    out = {"design": design, "status": "exploratory", "mode": mode,
           "rows": "trained attack" if mode == "single" else "attack left out of training", "tables": {}}
    for source in ("mimic", "vitaldb"):
        for level in ("ward", "bed"):
            r = run(cfg, source, level, mode)
            out["tables"][f"{source} {level}"] = r
            print(f"\n{source} {level} (rows trained, columns tested; detected (chance))")
            print(f"{'':6s}" + "".join(f"{a:>13s}" for a in ATT) + "   FA")
            for t in ATT:
                c = r["trained"][t]["tested"]
                fa = r["trained"][t]["false_alarms"]
                fa_s = (f"{fa['false_alarms']}/{fa['hours']}" if level == "ward" else f"{fa['ward_alarms']}/{fa['ward_hours']}") + \
                       (" rej" if fa["test"]["rejected"] else "")
                print(f"{t:6s}" + "".join(f"{c[a]['detected']:>6d} ({c[a]['chance']:4.1f})" for a in ATT) + "   " + fa_s)
            Path("results/audit").mkdir(parents=True, exist_ok=True)
            Path(target).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
