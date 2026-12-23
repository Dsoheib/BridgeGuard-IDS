"""VitalDB study: fetch the three tracks of every case of one zone (protocol/VITALDB_PROTOCOL.md §9).

V-C is fetched only with --allow-zone, after the design is frozen. Raw API bytes are stored gzipped under
vitaldb_data/tracks/<tid>.csv.gz; their hashes go to lockbox/vitaldb_tracks_<zone>.json.
"""
import argparse
import gzip
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

TRACKS = Path("vitaldb_data/tracks")


def get(api, tid, tries=5):
    path = TRACKS / f"{tid}.csv.gz"
    if not path.exists():
        for k in range(tries):
            try:
                raw = urllib.request.urlopen(f"{api}/{tid}", timeout=60).read()
                break
            except Exception:
                if k == tries - 1:
                    raise
                time.sleep(2 ** k)
        if raw[:2] != b"\x1f\x8b":
            raw = gzip.compress(raw, mtime=0)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.rename(path)
    return tid, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone", choices=["VA", "VB", "VC"], required=True)
    ap.add_argument("--allow-zone", action="store_true", help="required for V-C")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.zone == "VC" and not a.allow_zone:
        raise PermissionError("V-C is fetched only with --allow-zone, after the design is frozen")
    api = yaml.safe_load(open("configs/protocol.yaml"))["vitaldb"]["api"]
    zone = json.loads(Path("lockbox/vitaldb_zones.json").read_text())["zones"][a.zone]
    tids = [t for c in zone["cases"] for t in zone["tracks"][str(c)].values()]
    TRACKS.mkdir(parents=True, exist_ok=True)
    out = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (tid, h) in enumerate(ex.map(lambda t: get(api, t), tids), 1):
            out[tid] = h
            if i % 500 == 0:
                print(f"{a.zone}: {i}/{len(tids)}", flush=True)
    Path(f"lockbox/vitaldb_tracks_{a.zone}.json").write_text(json.dumps(dict(sorted(out.items())), indent=0))
    print(f"{a.zone}: {len(out)} tracks")


if __name__ == "__main__":
    main()
