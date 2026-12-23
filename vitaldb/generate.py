"""VitalDB study: tracks -> bridge event stream (protocol/VITALDB_PROTOCOL.md §2).

Each track sample goes to the nearest whole second (last sample wins); samples that are absent, non-finite or <= 0 are
missing. The 1 s frame is then passed to the MIMIC generator's record_events(), so messages, NEWS2 bands, the 60 s
re-arm and the disarmed record start are the same code. A record is one case from its first to its last present second.
Records are scheduled with generator.schedule() on their generated lengths; zones end at the all-beds-occupied cut.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "testbed"))
from generator import EPOCH, RECORD_GAP_S, SIGNALS, _gzip_writer, merge_beds, record_events, schedule  # noqa: E402

TRACKS = Path("vitaldb_data/tracks")


def load_case(tracks: dict, floor: float) -> pd.DataFrame:
    """1 s frame (t = 0, 1, ...) with HR, SpO2, RESP; NaN where missing. Empty if no signal is present."""
    cols = {}
    for sig, tid in tracks.items():
        d = pd.read_csv(TRACKS / f"{tid}.csv.gz")
        t, x = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
        ok = np.isfinite(t) & np.isfinite(x) & (x > floor)
        cols[sig] = pd.Series(x[ok], index=np.rint(t[ok]).astype(np.int64)).groupby(level=0).last()
    present = [s.index for s in cols.values() if len(s)]
    if not present:
        return pd.DataFrame(columns=list(SIGNALS) + ["t"])
    lo = min(int(i.min()) for i in present)
    hi = max(int(i.max()) for i in present)
    df = pd.DataFrame({s: cols[s].reindex(np.arange(lo, hi + 1)).to_numpy(float) for s in SIGNALS})
    df["t"] = np.arange(hi - lo + 1, dtype=float)
    return df


def write_bed(entries, frames, path: Path, cut: pd.Timestamp) -> None:
    with _gzip_writer(path) as f:
        f.write("timestamp,type,topic,message,heart_rate\n")
        for e in entries:
            if EPOCH + pd.to_timedelta(e["offset_s"], unit="s") > cut:
                break
            ev = record_events(frames[e["path"]], e["bed"], e["offset_s"])
            ev["_emg"] = (ev["type"] == "emergency").astype(int)
            ev = ev.sort_values(["timestamp", "_emg"], kind="stable")
            ev = ev[ev["timestamp"] <= cut].drop(columns="_emg")
            ev.to_csv(f, index=False, header=False, date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone", choices=["VA", "VB", "VC"], required=True)
    ap.add_argument("--allow-zone", action="store_true", help="required for V-B and V-C")
    a = ap.parse_args()
    if a.zone != "VA" and not a.allow_zone:
        raise PermissionError(f"{a.zone} is generated only with --allow-zone")
    v = yaml.safe_load(open("configs/protocol.yaml"))["vitaldb"]
    zl = json.loads(Path("lockbox/vitaldb_zones.json").read_text())
    zone, cases = zl["zones"][a.zone], zl["zones"][a.zone]["tracks"]
    frames, by_subject, empty = {}, {}, []
    case_subject = {}
    meta = pd.read_csv("vitaldb_data/meta/cases.csv.gz", usecols=["caseid", "subjectid"])
    case_subject = dict(zip(meta["caseid"], meta["subjectid"]))
    for c in zone["cases"]:
        df = load_case(cases[str(c)], v["missing_at_or_below"])
        if df.empty:
            empty.append(c)
            continue
        frames[c] = df
        by_subject.setdefault(int(case_subject[c]), []).append({"path": c, "n_samples": len(df)})
    subjects = [s for s in zone["subjects"] if s in by_subject]
    plan, bed_end = schedule(subjects, by_subject, v["n_beds"])
    cut = EPOCH + pd.to_timedelta(min(bed_end.values()) - RECORD_GAP_S, unit="s")
    out = Path(v["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    parts = [out / f"zone_{a.zone}_bed{b}.csv.gz" for b in range(v["n_beds"])]
    for b, q in enumerate(parts):
        write_bed([e for e in plan if e["bed"] == b], frames, q, cut)
    path = out / f"zone_{a.zone}_events.csv.gz"
    s = merge_beds(parts, path)
    for q in parts:
        q.unlink()
    (out / f"zone_{a.zone}_plan.json").write_text(json.dumps({"plan": plan, "all_beds_occupied_until": str(cut)},
                                                              indent=1, default=int))
    summary = {"zone": a.zone, "n_beds": v["n_beds"], **s, "all_beds_occupied_until": str(cut),
               "occupied_hours": round((cut - EPOCH).total_seconds() / 3600, 1),
               "metadata_occupied_hours": zone["metadata_occupied_hours"], "cases_without_signal": empty,
               "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    man = Path("lockbox/vitaldb_manifest.json")
    m = json.loads(man.read_text()) if man.exists() else {}
    m[a.zone] = summary
    man.write_text(json.dumps(m, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
