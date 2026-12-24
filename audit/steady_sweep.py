"""Exploratory (design note protocol/STEADY_SWEEP_DESIGN.md): Steady at 2-64 alerts per hour, calibration zones only.

Inject Steady at each rate into Zone B (MIMIC-III) or V-B (VitalDB), one copy of 30 episodes, with the frozen Steady
script whose waits are scaled by 8/r; score with the ten label-free scorers fitted on A / V-A and calibrated on B / V-B,
seed 0. Nothing reads C, D or V-C. Writes results/audit/steady_sweep.json; injection hashes to lockbox/sweep_*.json.
Usage: steady_sweep.py [mimic|vitaldb] [ward|bed]   (no arguments: all four, cached)
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
sys.path.insert(0, str(ROOT / "vitaldb"))
import perbed as PBR  # noqa: E402
import run as V  # noqa: E402
import run_testbed as R  # noqa: E402
from bridgeguard import baselines as BL  # noqa: E402
from bridgeguard import evaluate as E  # noqa: E402
from bridgeguard import inject  # noqa: E402
from bridgeguard import inject_testbed as T  # noqa: E402
from bridgeguard import perbed as PB  # noqa: E402
from bridgeguard import windows as W  # noqa: E402

RATES = [2, 4, 8, 16, 32, 64]
SEEDS = {("mimic", "ward"): 2040, ("mimic", "bed"): 2041, ("vitaldb", "ward"): 2042, ("vitaldb", "bed"): 2043}
OUT = {"mimic": Path("testbed_data/sweep"), "vitaldb": Path("vitaldb_data/sweep")}
MODELS = {("mimic", "ward"): Path("testbed_data/models"), ("mimic", "bed"): Path("testbed_data/models_perbed"),
          ("vitaldb", "ward"): Path("vitaldb_data/models_ward"), ("vitaldb", "bed"): Path("vitaldb_data/models_bed")}
SCORER_SEED = 0
RESULT = Path("results/audit/steady_sweep.json")


def name(r):
    return f"S{r:02d}"


def script(r):
    """Frozen Steady script with waits scaled by 8/r: round(2.375 r) waits in [round(2400/r), round(4800/r)] s."""
    return round(2.375 * r) + 1, (round(2400 / r), round(4800 / r))


_frozen_timing = T.episode_timing


def timing(attack, rng, cfg, a5_src, a2_src, pool_by_bed):
    if attack.startswith("S") and attack[1:].isdigit():
        n, wait = script(int(attack[1:]))
        ev, ln = inject.a5_script(rng, n_alerts=n, wait=wait)
        return ev["offset_s"].values, ln, None, None
    return _frozen_timing(attack, rng, cfg, a5_src, a2_src, pool_by_bed)


T.episode_timing = timing


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def windows(cfg, source, level):
    """Inject each rate into the calibration zone and window it; cached."""
    s, v = V.SOURCES[source], cfg["vitaldb"]
    events, pool = Path(str(s["events"]).format(s["B"])), Path(str(s["events"]).format(s["A"]))
    out = OUT[source] / level
    out.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(V.inject_cfg(cfg, SEEDS[(source, level)], source))
    c["copies"] = 1
    c["mode"] = dict(c["mode"], **{name(r): c["mode"]["A5-S"] for r in RATES})
    a5 = a2 = None                                        # Steady draws no development timing
    pool_df = T.zone_a_alerts(pool)
    if level == "ward":
        t = pd.concat([ch["timestamp"] for ch in pd.read_csv(events, usecols=["timestamp"], chunksize=2_000_000)],
                      ignore_index=True)
        spans = inject.stretches(t)
    else:
        spans = V.bed_spans_of(events, v["n_beds"])
    g = V.grid(cfg, s["manifest"], s["B"])
    wm, sm = cfg["windowing"]["window_minutes"], cfg["windowing"]["stride_minutes"]
    record = {"design": "protocol/STEADY_SWEEP_DESIGN.md", "source_events": str(events), "config": c, "files": {}}
    episodes = []
    for r in RATES:
        a = name(r)
        win = out / f"{a}_windows.csv"
        build = T.build if level == "ward" else T.build_bed_first
        ev, eps = build(a, spans, c, 0, pool_df, a5, a2, v["n_beds"])
        ev = ev.sort_values("timestamp", kind="stable").reset_index(drop=True)
        inj = out / f"{a}.csv.gz"
        ev.to_csv(inj, index=False, compression={"method": "gzip", "mtime": 0})
        record["files"][inj.name] = {"sha256": sha(inj), "rows": len(ev)}
        episodes += eps
        if not win.exists():
            if level == "ward":
                feats, _ = W.featurize_stream(R.merged_chunks(ev, [], src=events), g, wm, sm)
                feats.to_csv(win, index=False)
            else:
                _, hrs = PBR.window_beds(lambda: R.merged_chunks(ev, [], src=events), g, wm, sm, v["n_beds"])
                pd.concat(hrs, ignore_index=True).to_csv(win, index=False)
        print(source, level, a, len(eps), "episodes,", len(ev), "alerts", flush=True)
    (out / "episodes.json").write_text(json.dumps(episodes, indent=1))
    record["episodes_sha256"] = sha(out / "episodes.json")
    Path(f"lockbox/sweep_{source}_{level}.json").write_text(json.dumps(record, indent=1, default=str))
    return out, pd.DataFrame(episodes)


def zone_hours(source, level, zone):
    s = V.SOURCES[source]
    return V.load_hours((s["ww"] if level == "ward" else s["bw"]) / f"zone_{zone}_hours.csv")


def split(cfg, source, level):
    if source == "mimic":
        return R.split_a(cfg)[1:] if level == "ward" else PBR.split_a()[1:]
    s = V.SOURCES["vitaldb"]
    return V.ward_split(cfg, V.ward_hours(s["A"])) if level == "ward" else V.bed_split(cfg, V.bed_hours(s["A"]))


def scorers(cfg, source, level, feats, fit, ref, B):
    import joblib
    m = MODELS[(source, level)] / f"seed{SCORER_SEED}"
    yield "BridgeGuard (IF rank)", joblib.load(m / "detector.joblib").score, np.load(m / "calibration_B.npy")
    build = BL.build if level == "ward" else PB.build
    for nm in BL.BASELINES:
        x = build(nm, feats, cfg["select"]["impute"], SCORER_SEED, cfg)
        x = x.fit(fit, ref) if getattr(x, "uses_holdout", False) else x.fit(fit)
        yield nm, x.score, x.score(B)


def run(cfg, source, level):
    s = V.SOURCES[source]
    out, episodes = windows(cfg, source, level)
    feats = json.loads(Path(s[f"{level}_features"]).read_text())["selected"]
    fit, ref = split(cfg, source, level)
    B = zone_hours(source, level, s["B"])
    alpha = cfg["detector"]["alpha"]
    copies = {}
    for r in RATES:
        w = pd.read_csv(out / f"{name(r)}_windows.csv")
        copies[r] = E.at_starts(w, B) if level == "ward" else PBR.at_bed_starts(w, B)
    res = {}
    for nm, score, cal in scorers(cfg, source, level, feats, fit, ref, B):
        pc = E.pvalues(score(B), cal)
        if level == "ward":
            k = int((pc <= alpha).sum())
            fpr, fa = k / len(pc), {"false_alarms": k, "hours": len(pc)}
        else:
            bm = PBR.bed_metrics(pc, B, alpha, 4, cfg["detector"]["g2_fa_test_level"])
            fpr = bm["bed_hour_fpr"]
            fa = {"ward_alarms": bm["ward_alarms"], "ward_hours": bm["ward_hours"], "bed_hour_fpr": fpr}
        cells = {}
        for r, h in copies.items():
            ep = episodes[episodes["attack"] == name(r)]
            p = E.pvalues(score(h), cal)
            if level == "ward":
                eoh = E.episode_of_hour(h, ep)
                det = len({int(x) for x in eoh[(p <= alpha) & (eoh >= 0)]})
                n_e = pd.Series(eoh[eoh >= 0]).value_counts().reindex(ep["episode"].values, fill_value=0).values
                chance = float(sum(1 - (1 - fpr) ** n for n in n_e))
            else:
                cm = PBR.copy_bed_metrics(p, h, ep, alpha / 4, fpr, 40)
                det, chance = cm["episodes_detected"], cm["chance_episodes"]
            cells[str(r)] = {"detected": int(det), "chance": round(chance, 3),
                             "alerts_per_episode": script(r)[0]}
        res[nm] = {"clean_calibration_zone": fa, "rates": cells}
        print(f"{source} {level} {nm:24s} " + " ".join(f"{r}:{cells[str(r)]['detected']}" for r in RATES), flush=True)
    return res


def main():
    cfg = yaml.safe_load(open("configs/protocol.yaml"))
    out = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    out.update({"design": "protocol/STEADY_SWEEP_DESIGN.md", "status": "exploratory (calibration zones; seed 0)",
                "rates_per_hour": RATES})
    out.setdefault("tables", {})
    todo = [(sys.argv[1], sys.argv[2])] if len(sys.argv) == 3 else [(a, b) for a in ("mimic", "vitaldb")
                                                                       for b in ("ward", "bed")]
    for source, level in todo:
        out["tables"][f"{source} {level}"] = run(cfg, source, level)
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
