"""VitalDB study runner (protocol/VITALDB_PROTOCOL.md) and the supervised reference on both sources.

  windows --zone VA|VB|VC        ward windows and complete hours; bed windows and complete bed-hours
  select                         frozen label-free rule: ward (V-A windows), bed (V-A bed windows pooled, sorted)
  train                          ward and bed detectors: fit on V-A, calibrate on V-B
  design                         V-A rates, the Poisson rate and the section 7 predictions (also MIMIC Zone A, post hoc)
  sup-train --source S           inject the training zone, label attacked hours, fit the supervised reference (section 8)
  inject | copies | evaluate     V-C at the ward and bed level (one look)
  sup-evaluate --source S        supervised reference on V-C (vitaldb) or on MIMIC Zones C and D (exploratory)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
import measure_bed_rates as MR  # noqa: E402
import perbed as PBR  # noqa: E402
import run_testbed as R  # noqa: E402
import run_dev  # noqa: E402
from bridgeguard import evaluate as E  # noqa: E402
from bridgeguard import inject  # noqa: E402
from bridgeguard import inject_testbed as T  # noqa: E402
from bridgeguard import windows as W  # noqa: E402
from bridgeguard.hours import hourly_complete  # noqa: E402
from bridgeguard.supervised import SupervisedRF  # noqa: E402
from generator import EPOCH  # noqa: E402

ATTACKS = ["A5-S", "A5-R", "A5-P", "A5-M", "A5-U", "A2"]
LOW_RATE = ["A5-S", "A5-R", "A5-P", "A5-M", "A5-U"]
D = Path("vitaldb_data")
RES = Path("results/vitaldb")
SOURCES = {
    "vitaldb": {"events": D / "zones" / "zone_{}_events.csv.gz", "ww": D / "windows", "bw": D / "bedwindows",
                "A": "VA", "B": "VB", "ward_test": "VC", "bed_test": "VC", "manifest": "lockbox/vitaldb_manifest.json",
                "ward_features": RES / "ward" / "selected_features.json",
                "bed_features": RES / "bed" / "selected_features.json",
                "ward_episodes": D / "injected_ward" / "episodes.json",
                "bed_episodes": D / "injected_bed" / "episodes.json",
                "sup_dir": D / "supervised", "out": RES},
    "mimic": {"events": Path("testbed_data/zones/zone_{}_events.csv.gz"), "ww": Path("testbed_data/windows"),
              "bw": Path("testbed_data/bedwindows"), "A": "A", "B": "B", "ward_test": "C", "bed_test": "D",
              "manifest": "lockbox/testbed_manifest.json",
              "ward_features": Path("results/testbed/selected_features.json"),
              "bed_features": Path("results/perbed/selected_features.json"),
              "ward_episodes": Path("testbed_data/injected/episodes.json"),
              "bed_episodes": Path("testbed_data/injected_D/episodes.json"),
              "sup_dir": Path("testbed_data/supervised"), "out": Path("results/supervised_mimic")},
}


def cfg_all():
    return yaml.safe_load(open("configs/protocol.yaml"))


def grid(cfg, manifest, zone):
    man = json.loads(Path(manifest).read_text())[zone]
    return W.grid(EPOCH, pd.Timestamp(man["all_beds_occupied_until"]), cfg["windowing"]["window_minutes"],
                  cfg["windowing"]["stride_minutes"])


def stage_windows(cfg, zone, allow):
    if zone != "VA" and not allow:
        raise PermissionError(f"{zone} is windowed only with --allow-zone")
    s = SOURCES["vitaldb"]
    wm, sm = cfg["windowing"]["window_minutes"], cfg["windowing"]["stride_minutes"]
    g = grid(cfg, s["manifest"], zone)
    src = Path(str(s["events"]).format(zone))
    feats, spans = W.featurize_stream(src, g, wm, sm)
    s["ww"].mkdir(parents=True, exist_ok=True)
    feats.to_csv(s["ww"] / f"zone_{zone}.csv", index=False)
    hours = hourly_complete(feats, None, sm, wm, spans=spans)
    hours.to_csv(s["ww"] / f"zone_{zone}_hours.csv", index=False)
    wins, hrs = PBR.window_beds(lambda: src, g, wm, sm, cfg["vitaldb"]["n_beds"])
    s["bw"].mkdir(parents=True, exist_ok=True)
    pd.concat(wins, ignore_index=True).to_csv(s["bw"] / f"zone_{zone}_windows.csv", index=False)
    pd.concat(hrs, ignore_index=True).to_csv(s["bw"] / f"zone_{zone}_hours.csv", index=False)
    print(json.dumps({"zone": zone, "windows": len(feats), "complete_hours": len(hours), "stretches": len(spans),
                      "ward_alerts_per_hour_median": float(hours["alert_frequency_per_hour"].median()),
                      "complete_bed_hours_per_bed": [len(h) for h in hrs]}))


def ward_hours(zone):
    if zone == "VC":
        raise PermissionError("design steps never read V-C")
    return pd.read_csv(SOURCES["vitaldb"]["ww"] / f"zone_{zone}_hours.csv")


def bed_hours(zone):
    if zone == "VC":
        raise PermissionError("design steps never read V-C")
    return pd.read_csv(SOURCES["vitaldb"]["bw"] / f"zone_{zone}_hours.csv").sort_values(["hour_index", "bed"],
                                                                                       kind="stable")


def ward_split(cfg, A):
    cut = int(len(A) * (1 - cfg["detector"]["holdout_frac"]))
    return A.iloc[:cut], A.iloc[cut:]


def bed_cut_hour(cfg):
    """Bed-level hold-out = the V-A ward-hour cut (PERBED_PROTOCOL 7.2), as an hour index."""
    A = ward_hours("VA")
    return int(A["hour_index"].iloc[int(len(A) * (1 - cfg["detector"]["holdout_frac"]))])


def bed_split(cfg, A):
    h = bed_cut_hour(cfg)
    return A[A["hour_index"] < h], A[A["hour_index"] >= h]


def stage_select(cfg):
    s = SOURCES["vitaldb"]
    run_dev.stage_select(cfg, s["ww"] / "zone_VA.csv", RES / "ward")
    w = pd.read_csv(s["bw"] / "zone_VA_windows.csv")
    pooled = s["bw"] / "zone_VA_windows_pooled_sorted.csv"
    w.sort_values(["window_start_time", "bed"], kind="stable").drop(columns="bed").to_csv(pooled, index=False)
    run_dev.stage_select(cfg, pooled, RES / "bed")


def stage_train(cfg):
    A = ward_hours("VA")
    fit, ref = ward_split(cfg, A)
    run_dev.stage_train(cfg, RES / "ward" / "selected_features.json", A, ward_hours("VB"), D / "models_ward",
                       RES / "ward" / "train_report.json", split=(fit, ref))
    Ab = bed_hours("VA")
    fit, ref = bed_split(cfg, Ab)
    rp = RES / "bed" / "train_report.json"
    run_dev.stage_train(cfg, RES / "bed" / "selected_features.json", Ab, bed_hours("VB"), D / "models_bed", rp,
                       split=(fit, ref))
    rep = json.loads(rp.read_text())
    for seed in cfg["seeds"]:
        cal = np.load(D / "models_bed" / f"seed{seed}" / "calibration_B.npy")
        top = int((cal >= cal.max()).sum())
        rep["seeds"][str(seed)]["min_p_zone_B_ranks_can_return"] = round((1 + top) / (len(cal) + 1), 5)
    rep["bed_alarm_threshold"] = cfg["detector"]["alpha"] / cfg["vitaldb"]["n_beds"]
    rep["holdout_rule"] = f"fit: hour_index < {bed_cut_hour(cfg)}; rank reference: from {bed_cut_hour(cfg)}"
    rep["fit_bed_hours"], rep["rank_reference_bed_hours"] = len(fit), len(ref)
    rp.write_text(json.dumps(rep, indent=1))


def dev_emergencies(path):
    d = pd.read_csv(path, usecols=["timestamp", "type", "topic", "heart_rate", "emergency_type", "message"])
    d = d[d["type"] == "emergency"].reset_index(drop=True)
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    return d


def predict(cfg, events_gz, hours_csv, n_beds, rate, q, seed=MR.SEED):
    """Section 7: simulated attacked-hour counts on the training zone against its clean distribution (no detector)."""
    from functools import partial
    em, bed = MR.zone_a_counts(events_gz, hours_csv, n_beds)
    ward = bed.sum(axis=1)
    length = pd.Timedelta(hours=cfg["testbed_inject"]["episode_hours"])
    a5, a2 = dev_emergencies(cfg["inject"]["attack5_file"]), dev_emergencies(cfg["inject"]["attack2_file"])
    ref = em.assign(timestamp=em["t"], topic="", heart_rate=np.nan, emergency_type="", message="")
    ref_by_bed = {b: ref[ref["bed"] == b].reset_index(drop=True) for b in range(n_beds)}
    procs = {"A5-S": inject.a5_script, "A5-R": partial(inject.replay, source=a5, length=length),
             "A5-P": partial(inject.poisson, mean_gap_min=60 / rate, length=length), "A5-M": None,
             "A5-U": partial(inject.poisson, mean_gap_min=60 / cfg["testbed_inject"]["a5u_rate_per_hour"],
                             length=length),
             "A2": partial(inject.replay, source=a2, length=length)}
    mode = cfg["testbed_inject"]["mode"]
    rng = np.random.default_rng(seed)
    w95, b95 = float(np.percentile(ward, 100 * q)), float(np.percentile(bed.ravel(), 100 * q))
    out = {"complete_hours": len(ward), "ward_alerts_per_hour": MR.q(ward), "per_bed_alerts_per_hour": MR.q(bed.ravel()),
           "per_bed_mean": round(float(bed.mean()), 3), "per_bed_mean_by_bed": [round(float(x), 2) for x in bed.mean(0)],
           "clean_ward_quantile": w95, "clean_bed_quantile": b95, "quantile": q, "attacks": {}}
    for name, make in procs.items():
        inj, frac = [], []
        for _ in range(MR.N_EPISODES):
            if make is None:
                ev, ln = inject.replay(rng, ref_by_bed[int(rng.integers(n_beds))], length)
            else:
                ev, ln = make(rng)
            for k, f in MR.episode_hours(ev["offset_s"].values, ln.total_seconds(), rng):
                inj.append(k)
                frac.append(f)
        inj, frac = np.array(inj), np.array(frac)
        h, b = rng.integers(len(ward), size=len(inj)), rng.integers(n_beds, size=len(inj))
        own = np.rint(bed[h, b] * frac).astype(int) if mode[name] == "replace" else 0
        wh, bh = ward[h] - own + inj, bed[h, b] - own + inj
        r = {"mode": mode[name], "injected_per_attacked_hour_median": float(np.median(inj)),
             "ward_hour_median": float(np.median(wh)), "bed_hour_median": float(np.median(bh))}
        if name in LOW_RATE:
            r["ward_prediction"] = "visible" if r["ward_hour_median"] > w95 else "invisible"
            r["bed_prediction"] = "visible" if r["bed_hour_median"] > b95 else "invisible"
        out["attacks"][name] = r
    return out


def stage_design(cfg):
    v = cfg["vitaldb"]
    s = SOURCES["vitaldb"]
    _, bed = MR.zone_a_counts(Path(str(s["events"]).format("VA")), s["ww"] / "zone_VA_hours.csv", v["n_beds"])
    rate = round(float(bed.mean()), 3)
    vd = predict(cfg, Path(str(s["events"]).format("VA")), s["ww"] / "zone_VA_hours.csv", v["n_beds"], rate,
                 v["prediction_quantile"])
    vd["poisson_rate_per_hour"] = rate
    vd["sparse_below_mean"] = v["sparse_rate_per_hour"] < rate
    m = SOURCES["mimic"]
    mm = predict(cfg, Path(str(m["events"]).format("A")), m["ww"] / "zone_A_hours.csv", cfg["testbed"]["n_beds"],
                 cfg["testbed_inject"]["a5p_rate_per_hour"], v["prediction_quantile"])
    mm["note"] = "post hoc: MIMIC Zones C and D were scored before this rule was written"
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "design.json").write_text(json.dumps({"vitaldb_VA": vd, "mimic_A": mm}, indent=1))
    for name, d in (("V-A", vd), ("MIMIC A", mm)):
        print(name, "ward", d["ward_alerts_per_hour"], "bed", d["per_bed_alerts_per_hour"])
        for a, r in d["attacks"].items():
            print(" ", a, r)


def inject_cfg(cfg, seed, source):
    c = dict(cfg["testbed_inject"], seed=seed)
    if source == "vitaldb":
        c["a5p_rate_per_hour"] = json.loads((RES / "design.json").read_text())["vitaldb_VA"]["poisson_rate_per_hour"]
    return c


def bed_spans_of(events_gz, n_beds):
    bed_t = {b: [] for b in range(n_beds)}
    for ch in pd.read_csv(events_gz, usecols=["timestamp", "topic"], chunksize=2_000_000):
        bed = ch["topic"].str.split("/").str[1].str[3:].astype(int).values
        for b in range(n_beds):
            bed_t[b].append(ch["timestamp"].values[bed == b])
    return {b: inject.stretches(pd.Series(np.concatenate(v))) for b, v in bed_t.items()}


def make_injections(cfg, events_gz, pool_gz, c, level, n_beds, out_dir, record_path):
    """Six attacks x copies into one zone; ward placement as Zone C, bed placement bed-first as Zone D."""
    a5, a2 = dev_emergencies(cfg["inject"]["attack5_file"]), dev_emergencies(cfg["inject"]["attack2_file"])
    pool = T.zone_a_alerts(pool_gz)
    if level == "ward":
        t = pd.concat([ch["timestamp"] for ch in pd.read_csv(events_gz, usecols=["timestamp"], chunksize=2_000_000)],
                      ignore_index=True)
        spans = inject.stretches(t)
    else:
        spans = bed_spans_of(events_gz, n_beds)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"config": c, "level": level, "source_events": str(events_gz), "files": {}, "episodes": []}
    for attack in ATTACKS:
        for k in range(c["copies"]):
            if level == "ward":
                ev, eps = T.build(attack, spans, c, k, pool, a5, a2, n_beds)
            else:
                ev, eps = T.build_bed_first(attack, spans, c, k, pool, a5, a2, n_beds)
            ev = ev.sort_values("timestamp", kind="stable").reset_index(drop=True)
            path = out_dir / f"{attack}_copy{k}.csv.gz"
            ev.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
            record["files"][path.name] = {"sha256": R._sha(path), "rows": len(ev)}
            record["episodes"] += eps
            print(f"{level} {attack} copy {k}: {len(eps)} episodes, {len(ev)} injected alerts", flush=True)
    (out_dir / "episodes.json").write_text(json.dumps(record["episodes"], indent=1))
    del record["episodes"]
    record["episodes_sha256"] = R._sha(out_dir / "episodes.json")
    Path(record_path).write_text(json.dumps(record, indent=1))


def make_copies(cfg, events_gz, g, inj_dir, level, n_beds, out_dir, prefix):
    wm, sm = cfg["windowing"]["window_minutes"], cfg["windowing"]["stride_minutes"]
    episodes = pd.DataFrame(json.loads((inj_dir / "episodes.json").read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    for attack in ATTACKS:
        for k in range(cfg["testbed_inject"]["copies"]):
            name = f"{attack}_copy{k}"
            ep = episodes[(episodes["attack"] == attack) & (episodes["copy"] == k)]
            removals = [(r["bed"], pd.Timestamp(r["start"]), pd.Timestamp(r["end"]))
                        for _, r in ep.iterrows() if r["mode"] == "replace"]
            injected = pd.read_csv(inj_dir / f"{name}.csv.gz")
            if level == "ward":
                feats, _ = W.featurize_stream(R.merged_chunks(injected, removals, src=events_gz), g, wm, sm)
                feats.to_csv(out_dir / f"{prefix}_{name}.csv", index=False)
            else:
                _, hrs = PBR.window_beds(lambda: R.merged_chunks(injected, removals, src=events_gz), g, wm, sm, n_beds)
                pd.concat(hrs, ignore_index=True).to_csv(out_dir / f"{prefix}_{name}_hours.csv", index=False)
            print(level, name, flush=True)


def stage_inject(cfg):
    v = cfg["vitaldb"]
    s = SOURCES["vitaldb"]
    src, pool = Path(str(s["events"]).format("VC")), Path(str(s["events"]).format("VA"))
    make_injections(cfg, src, pool, inject_cfg(cfg, v["inject_seed_ward"], "vitaldb"), "ward", v["n_beds"],
                    D / "injected_ward", "lockbox/vitaldb_injections_ward.json")
    make_injections(cfg, src, pool, inject_cfg(cfg, v["inject_seed_bed"], "vitaldb"), "bed", v["n_beds"],
                    D / "injected_bed", "lockbox/vitaldb_injections_bed.json")


def stage_copies(cfg):
    v = cfg["vitaldb"]
    s = SOURCES["vitaldb"]
    src, g = Path(str(s["events"]).format("VC")), grid(cfg, s["manifest"], "VC")
    make_copies(cfg, src, g, D / "injected_ward", "ward", v["n_beds"], s["ww"], "zone_VC")
    make_copies(cfg, src, g, D / "injected_bed", "bed", v["n_beds"], s["bw"], "zone_VC")


def load_hours(path):
    h = pd.read_csv(path)
    h["window_start_time"] = pd.to_datetime(h["window_start_time"])
    h["window_end_time"] = pd.to_datetime(h["window_end_time"])
    return h


def names(cfg):
    return [f"{a}_copy{k}" for a in ATTACKS for k in range(cfg["testbed_inject"]["copies"])]


def bed_evaluate(cfg, features, fit, ref, B, clean, copies, episodes, models, out_path, tag, extra=None):
    """Zone D evaluation (perbed.stage_evaluate) with explicit inputs. extra: {name: (score, calibration)} per seed."""
    import joblib
    from bridgeguard import baselines as BL
    from bridgeguard import perbed as PB
    d, s = cfg["detector"], cfg["select"]
    alpha, n_beds = d["alpha"], 4

    def scorers(seed):
        if models is not None:
            det = joblib.load(models / f"seed{seed}" / "detector.joblib")
            yield "BridgeGuard (IF rank)", det.score, np.load(models / f"seed{seed}" / "calibration_B.npy")
            for name in BL.BASELINES:
                m = PB.build(name, features, s["impute"], seed, cfg)
                m = m.fit(fit, ref) if getattr(m, "uses_holdout", False) else m.fit(fit)
                yield name, m.score, m.score(B)
        if extra is not None:
            yield from extra(seed)

    res = {"protocol": tag, "alpha": alpha, "bed_alarm_threshold": alpha / n_beds, "clean_bed_hours": len(clean),
           "seeds": {}}
    for seed in cfg["seeds"]:
        res["seeds"][seed] = {}
        for name, score, cal in scorers(seed):
            pc = E.pvalues(score(clean), cal)
            r = {"min_attainable_p": round(float((1 + (cal >= cal.max()).sum()) / (len(cal) + 1)), 5),
                 "clean": PBR.bed_metrics(pc, clean, alpha, n_beds, d["g2_fa_test_level"]), "copies": {}}
            if not np.isfinite(cal).all():
                r["scored_share_B"] = round(float(np.isfinite(cal).mean()), 3)
            for c, h in copies.items():
                attack, k = c.rsplit("_copy", 1)
                ep = episodes[(episodes["attack"] == attack) & (episodes["copy"] == int(k))]
                r["copies"][c] = PBR.copy_bed_metrics(E.pvalues(score(h), cal), h, ep, alpha / n_beds,
                                                      r["clean"]["bed_hour_fpr"], 40)
            res["seeds"][seed][name] = r
    if models is not None:
        bg = res["seeds"][d["primary_seed"]]["BridgeGuard (IF rank)"]
        g = d["g2_copy"]
        a5s, a5r = (bg["copies"][f"{a}_copy{g}"]["episodes_detected"] for a in ("A5-S", "A5-R"))
        rejected = bg["clean"]["ward_calibration_test"]["rejected"]
        res["gate"] = {"A5-S_recall": a5s, "A5-R_recall": a5r, "ward_calibration_rejected": rejected,
                       "pass": a5s >= 24 and a5r >= 24 and not rejected}
    Path(out_path).write_text(json.dumps(res, indent=1))
    p0 = res["seeds"][d["primary_seed"]]
    for name, r in p0.items():
        cl = r["clean"]
        cells = " ".join(f"{a}:{r['copies'][f'{a}_copy0']['episodes_detected']:>2d}"
                         f"({r['copies'][f'{a}_copy0']['chance_episodes']:.1f})" for a in ATTACKS)
        print(f"{name:24s} ward FA {cl['ward_alarms']:>3d}/{cl['ward_hours']} bed FPR {cl['bed_hour_fpr']:.4f}  {cells}")
    if "gate" in res:
        print("gate:", res["gate"])


def ward_evaluate_extra(cfg, clean, copy_hours, episodes, extra, out_path, tag):
    """Ward-level scoring of extra scorers only (the supervised reference), with evaluate_core's metrics."""
    alpha = cfg["detector"]["alpha"]
    res = {"protocol": tag, "alpha": alpha, "clean_hours": len(clean), "following_minutes": 40, "seeds": {}}
    for seed in cfg["seeds"]:
        res["seeds"][seed] = {}
        for name, score, cal in extra(seed):
            r = {"min_attainable_p": round(float((1 + (cal >= cal.max()).sum()) / (len(cal) + 1)), 4),
                 "clean": E.clean_metrics(E.pvalues(score(clean), cal), alpha), "copies": {}}
            r["clean"]["calibration_test"] = E.calibration_test(r["clean"]["false_alarms"], r["clean"]["hours"], alpha,
                                                                cfg["detector"]["g2_fa_test_level"])
            for c, h in copy_hours.items():
                attack, k = c.rsplit("_copy", 1)
                ep = episodes[(episodes["attack"] == attack) & (episodes["copy"] == int(k))]
                p = E.pvalues(score(h), cal)
                m = E.copy_metrics(p, E.episode_of_hour(h, ep), len(ep), alpha,
                                   following=E.following_hours(h, ep, 40))
                fpr = r["clean"]["false_alarms"] / r["clean"]["hours"]
                n_e = pd.Series(E.episode_of_hour(h, ep)).value_counts()
                m["chance_episodes"] = round(float(sum(1 - (1 - fpr) ** n for i, n in n_e.items() if i >= 0)), 2)
                r["copies"][c] = m
            res["seeds"][seed][name] = r
    Path(out_path).write_text(json.dumps(res, indent=1))
    r = res["seeds"][cfg["detector"]["primary_seed"]]
    for name, x in r.items():
        print(f"{name:24s} FA {x['clean']['false_alarms']}/{x['clean']['hours']} " + " ".join(
            f"{a}:{x['copies'][f'{a}_copy0']['episodes_detected']}({x['copies'][f'{a}_copy0']['chance_episodes']})"
            for a in ATTACKS))


def stage_evaluate(cfg):
    s = SOURCES["vitaldb"]
    feats = json.loads((RES / "ward" / "selected_features.json").read_text())["selected"]
    A = ward_hours("VA")
    fit, ref = ward_split(cfg, A)
    clean = load_hours(s["ww"] / "zone_VC_hours.csv")
    episodes = pd.DataFrame(json.loads((D / "injected_ward" / "episodes.json").read_text()))
    copy_hours = {c: E.at_starts(pd.read_csv(s["ww"] / f"zone_VC_{c}.csv"), clean) for c in names(cfg)}
    run_dev.evaluate_core(cfg, feats, fit, ref, ward_hours("VB"), clean, copy_hours, episodes, D / "models_ward",
                         RES / "ward" / "eval_VC.json", "protocol/VITALDB_PROTOCOL.md", following_minutes=40, v20_gate=False)
    feats = json.loads((RES / "bed" / "selected_features.json").read_text())["selected"]
    fit, ref = bed_split(cfg, bed_hours("VA"))
    clean = load_hours(s["bw"] / "zone_VC_hours.csv")
    episodes = pd.DataFrame(json.loads((D / "injected_bed" / "episodes.json").read_text()))
    copies = {c: PBR.at_bed_starts(pd.read_csv(s["bw"] / f"zone_VC_{c}_hours.csv"), clean) for c in names(cfg)}
    bed_evaluate(cfg, feats, fit, ref, bed_hours("VB"), clean, copies, episodes, D / "models_bed",
                 RES / "bed" / "eval_VC.json", "protocol/VITALDB_PROTOCOL.md")


# ---- supervised reference (section 8) ----

def sup_training_set(cfg, source, level):
    """Clean training-zone hours (label 0) and the attacked hours of its injected copies (label 1)."""
    s = SOURCES[source]
    v = cfg["vitaldb"]
    events = Path(str(s["events"]).format(s["A"]))
    n_beds = 4
    seed = v["supervised_seed_ward"] if level == "ward" else v["supervised_seed_bed"]
    inj = s["sup_dir"] / f"injected_{level}"
    win = s["sup_dir"] / f"windows_{level}"
    if not (inj / "episodes.json").exists():
        make_injections(cfg, events, events, inject_cfg(cfg, seed, source), level, n_beds, inj,
                        s["sup_dir"] / f"injections_{level}.json")
    if not all((win / (f"A_{c}.csv" if level == "ward" else f"A_{c}_hours.csv")).exists() for c in names(cfg)):
        make_copies(cfg, events, grid(cfg, s["manifest"], s["A"]), inj, level, n_beds, win, "A")
    episodes = pd.DataFrame(json.loads((inj / "episodes.json").read_text()))
    if level == "ward":
        clean = load_hours(s["ww"] / f"zone_{s['A']}_hours.csv")
    else:
        clean = load_hours(s["bw"] / f"zone_{s['A']}_hours.csv")
    parts, ys = [clean], [np.zeros(len(clean), int)]
    for c in names(cfg):
        attack, k = c.rsplit("_copy", 1)
        ep = episodes[(episodes["attack"] == attack) & (episodes["copy"] == int(k))]
        if level == "ward":
            h = E.at_starts(pd.read_csv(win / f"A_{c}.csv"), clean)
            on = E.episode_of_hour(h, ep) >= 0
        else:
            h = PBR.at_bed_starts(pd.read_csv(win / f"A_{c}_hours.csv"), clean)
            st, en = h["window_start_time"].values, h["window_end_time"].values
            on = np.zeros(len(h), bool)
            for _, r in ep.iterrows():
                on |= ((h["bed"].values == r["bed"]) & (st <= np.datetime64(pd.Timestamp(r["end"])))
                       & (en > np.datetime64(pd.Timestamp(r["start"]))))
        parts.append(h[on])
        ys.append(np.ones(int(on.sum()), int))
    cols = list(clean.columns)
    X = pd.concat([p[cols] for p in parts], ignore_index=True)
    return X, np.concatenate(ys)


def sup_models(cfg, source, level):
    s = SOURCES[source]
    rf = cfg["vitaldb"]["supervised_rf"]
    feats = json.loads(s[f"{level}_features"].read_text())["selected"]
    X, y = sup_training_set(cfg, source, level)
    B = load_hours((s["ww"] if level == "ward" else s["bw"]) / f"zone_{s['B']}_hours.csv")
    impute = cfg["select"]["impute"]

    def extra(seed):
        m = SupervisedRF(feats, impute, seed, rf["n_estimators"], rf["class_weight"]).fit(X, y)
        yield "Supervised RF (labels)", m.score, m.score(B)
    return extra, {"training_hours": int(len(y)), "attacked_hours": int(y.sum())}


def stage_sup_train(cfg, source):
    for level in ("ward", "bed"):
        _, info = sup_models(cfg, source, level)
        out = SOURCES[source]["out"]
        out.mkdir(parents=True, exist_ok=True)
        (out / f"supervised_{level}_training.json").write_text(json.dumps(info, indent=1))
        print(source, level, info)


def stage_sup_evaluate(cfg, source):
    s = SOURCES[source]
    tag = "protocol/VITALDB_PROTOCOL.md" if source == "vitaldb" else "protocol/VITALDB_PROTOCOL.md, section 8 (exploratory on MIMIC-III)"
    extra, _ = sup_models(cfg, source, "ward")
    clean = load_hours(s["ww"] / f"zone_{s['ward_test']}_hours.csv")
    episodes = pd.DataFrame(json.loads(s["ward_episodes"].read_text()))
    copy_hours = {c: E.at_starts(pd.read_csv(s["ww"] / f"zone_{s['ward_test']}_{c}.csv"), clean) for c in names(cfg)}
    ward_evaluate_extra(cfg, clean, copy_hours, episodes, extra, s["out"] / "supervised_ward.json", tag)
    extra, _ = sup_models(cfg, source, "bed")
    clean = load_hours(s["bw"] / f"zone_{s['bed_test']}_hours.csv")
    episodes = pd.DataFrame(json.loads(s["bed_episodes"].read_text()))
    copies = {c: PBR.at_bed_starts(pd.read_csv(s["bw"] / f"zone_{s['bed_test']}_{c}_hours.csv"), clean)
              for c in names(cfg)}
    bed_evaluate(cfg, None, None, None, None, clean, copies, episodes, None, s["out"] / "supervised_bed.json", tag,
                 extra=extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["windows", "select", "train", "design", "sup-train", "inject",
                                                       "copies", "evaluate", "sup-evaluate"])
    ap.add_argument("--zone", choices=["VA", "VB", "VC"])
    ap.add_argument("--allow-zone", action="store_true")
    ap.add_argument("--source", choices=list(SOURCES), default="vitaldb")
    a = ap.parse_args()
    cfg = cfg_all()
    if a.stage == "windows":
        stage_windows(cfg, a.zone, a.allow_zone)
    elif a.stage in ("sup-train", "sup-evaluate"):
        {"sup-train": stage_sup_train, "sup-evaluate": stage_sup_evaluate}[a.stage](cfg, a.source)
    else:
        {"select": stage_select, "train": stage_train, "design": stage_design, "inject": stage_inject,
         "copies": stage_copies, "evaluate": stage_evaluate}[a.stage](cfg)


if __name__ == "__main__":
    main()
