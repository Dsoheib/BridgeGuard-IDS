"""VitalDB study, step 2 (protocol/VITALDB_PROTOCOL.md §1, §3): metadata only, no track values.

Downloads the case and track tables, hashes them into lockbox/vitaldb_metadata.json, keeps the eligible cases (all three
tracks listed), shuffles the eligible subjects with the order seed and walks them into zones V-A, V-B, V-C by the
all-beds-occupied hours of generator.schedule() on case lengths (caseend - casestart). Writes lockbox/vitaldb_zones.json.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "testbed"))
from generator import RECORD_GAP_S, schedule  # noqa: E402

META = Path("vitaldb_data/meta")
ZONES = ("VA", "VB", "VC")


def fetch_meta(api):
    META.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("cases", "trks"):
        path = META / f"{name}.csv.gz"
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(f"{api}/{name}", timeout=120).read())
        out[name] = {"url": f"{api}/{name}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "bytes": path.stat().st_size}
    return out


def occupied_hours(subjects, cases_by_subject, n_beds):
    plan, bed_end = schedule(subjects, cases_by_subject, n_beds)
    return (min(bed_end.values()) - RECORD_GAP_S) / 3600


def main():
    v = yaml.safe_load(open("configs/protocol.yaml"))["vitaldb"]
    meta = fetch_meta(v["api"])
    cases, trks = pd.read_csv(META / "cases.csv.gz"), pd.read_csv(META / "trks.csv.gz")
    need = set(v["tracks"].values())
    listed = trks[trks["tname"].isin(need)].groupby("caseid")["tname"].nunique()
    eligible = cases[cases["caseid"].isin(listed[listed == len(need)].index)].sort_values("caseid")
    tids = trks[trks["caseid"].isin(eligible["caseid"]) & trks["tname"].isin(need)]
    subjects = np.sort(eligible["subjectid"].unique())
    order = [int(s) for s in np.random.default_rng(v["order_seed"]).permutation(subjects)]
    by_subject = {}
    for _, r in eligible.iterrows():
        by_subject.setdefault(int(r["subjectid"]), []).append(
            {"path": int(r["caseid"]), "n_samples": int(r["caseend"] - r["casestart"])})
    zones, i = {}, 0
    for z in ZONES:
        target, members = v["zone_hours"][z], []
        while i < len(order):
            members.append(order[i])
            i += 1
            if len(members) >= v["n_beds"] and occupied_hours(members, by_subject, v["n_beds"]) >= target:
                break
        else:
            raise RuntimeError(f"ran out of subjects in zone {z}")
        cids = [c["path"] for s in members for c in by_subject[s]]
        zones[z] = {"subjects": members, "cases": cids,
                    "metadata_occupied_hours": round(occupied_hours(members, by_subject, v["n_beds"]), 1),
                    "tracks": {str(c): {n: tids[(tids["caseid"] == c) & (tids["tname"] == t)]["tid"].iloc[0]
                                        for n, t in v["tracks"].items()} for c in cids}}
    out = {"protocol": "protocol/VITALDB_PROTOCOL.md", "metadata": meta, "eligible_cases": len(eligible),
           "eligible_subjects": len(subjects), "order_seed": v["order_seed"], "zones": zones}
    Path("lockbox/vitaldb_metadata.json").write_text(json.dumps(meta, indent=1))
    Path("lockbox/vitaldb_zones.json").write_text(json.dumps(out, indent=1))
    for z, d in zones.items():
        print(z, len(d["subjects"]), "subjects", len(d["cases"]), "cases", d["metadata_occupied_hours"], "h")
    print("eligible", len(eligible), "cases,", len(subjects), "subjects")


if __name__ == "__main__":
    main()
