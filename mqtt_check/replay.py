"""MQTT path check: one testbed ward hour through real brokers and a real bridge.

A Mosquitto ward broker bridges ward/# to a second Mosquitto (the clinical broker). The hour's messages are published
to the ward broker at their recorded offsets (QoS 1, real time unless --speed), a subscriber on the clinical broker
records arrival times, and the detector features of the hour are computed from the recorded timestamps and from the
arrival times. Writes results/mqtt_check/replay_<zone>.json. No detector is fitted or scored here.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bridgeguard import windows as W  # noqa: E402

WARD_PORT, CLIN_PORT = 18830, 18831


def brokers(tmp: Path):
    (tmp / "clin.conf").write_text(f"listener {CLIN_PORT} 127.0.0.1\nallow_anonymous true\n")
    (tmp / "ward.conf").write_text(
        f"listener {WARD_PORT} 127.0.0.1\nallow_anonymous true\n"
        f"connection clinical\naddress 127.0.0.1:{CLIN_PORT}\ntopic ward/# out 1\n"
        "cleansession true\nmax_queued_messages 0\n")
    exe = shutil.which("mosquitto") or "/opt/homebrew/sbin/mosquitto"
    clin = subprocess.Popen([exe, "-c", str(tmp / "clin.conf")], stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    ward = subprocess.Popen([exe, "-c", str(tmp / "ward.conf")], stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    return clin, ward


def pick_hour(hours_csv):
    """The first complete hour whose alert count equals the zone median (a typical hour, chosen without features)."""
    h = pd.read_csv(hours_csv)
    med = h["n_emergency"].median()
    row = h.iloc[int((h["n_emergency"] - med).abs().values.argmin())]
    return pd.Timestamp(row["window_start_time"]), float(med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="testbed_data/zones/zone_A_events.csv.gz")
    ap.add_argument("--hours", default="testbed_data/windows/zone_A_hours.csv")
    ap.add_argument("--name", default="mimic_A")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open("configs/protocol.yaml"))
    wm, sm = cfg["windowing"]["window_minutes"], cfg["windowing"]["stride_minutes"]
    start, med = pick_hour(a.hours)
    end = start + pd.Timedelta(minutes=wm)
    parts = []
    for ch in pd.read_csv(a.events, chunksize=2_000_000):
        t = pd.to_datetime(ch["timestamp"])
        parts.append(ch[(t >= start) & (t < end)])
        if t.iloc[-1] >= end:
            break
    ev = pd.concat(parts, ignore_index=True)
    ev["timestamp"] = pd.to_datetime(ev["timestamp"])
    off = (ev["timestamp"] - start).dt.total_seconds().values / a.speed

    recv = []
    lock = threading.Lock()

    def on_message(_c, _u, m):
        with lock:
            recv.append((time.time(), m.topic, m.payload.decode()))

    with tempfile.TemporaryDirectory() as tmp:
        clin, ward = brokers(Path(tmp))
        try:
            sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="clinical-sub")
            sub.on_message = on_message
            sub.connect("127.0.0.1", CLIN_PORT)
            sub.subscribe("ward/#", qos=1)
            sub.loop_start()
            pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="bed-publisher")
            pub.max_inflight_messages_set(1000)
            pub.connect("127.0.0.1", WARD_PORT)
            pub.loop_start()
            time.sleep(2)
            t0 = time.time() + 1.0
            sent = np.empty(len(ev))
            for i, (o, topic, msg) in enumerate(zip(off, ev["topic"].values, ev["message"].values)):
                d = t0 + o - time.time()
                if d > 0:
                    time.sleep(d)
                sent[i] = time.time()
                pub.publish(topic, msg, qos=1)
            time.sleep(10)
            pub.loop_stop()
            sub.loop_stop()
        finally:
            ward.terminate()
            clin.terminate()

    rx = pd.DataFrame(recv, columns=["t", "topic", "message"])
    key_tx = ev["topic"] + "|" + ev["message"]
    key_rx = rx["topic"] + "|" + rx["message"]
    lost = int((key_tx.value_counts().sub(key_rx.value_counts(), fill_value=0) > 0).sum())
    # match each sent message to its arrival by (topic, payload, occurrence)
    tx = pd.DataFrame({"k": key_tx, "sent": sent, "sched": t0 + off})
    tx["n"] = tx.groupby("k").cumcount()
    rx["k"], rx["n"] = key_rx, rx.groupby(key_rx).cumcount()
    m = tx.merge(rx[["k", "n", "t"]], on=["k", "n"], how="left")
    lat = (m["t"] - m["sched"]).dropna().values * 1000
    cap = ev.copy()
    cap["timestamp"] = start + pd.to_timedelta((m["t"].values - t0) * a.speed, unit="s")
    cap = cap.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    g = W.grid(start, end, wm, sm)
    f_gen = W.featurize(ev, g, wm, sm).iloc[0]
    f_cap = W.featurize(cap, g, wm, sm).iloc[0]
    feats = [c for c in f_gen.index if c not in ("window_start_time", "window_end_time")
             and isinstance(f_gen[c], (int, float, np.number))]
    diff = {c: {"recorded": float(f_gen[c]), "via_mqtt": float(f_cap[c]),
                "rel_diff": float(abs(f_cap[c] - f_gen[c]) / max(abs(f_gen[c]), 1e-12))} for c in feats}
    order = np.argsort(m["t"].fillna(np.inf).values, kind="stable")
    res = {"source": a.name, "hour_start": str(start), "zone_median_alerts_per_hour": med, "speed": a.speed,
           "brokers": "Mosquitto ward broker -> bridge (topic ward/# out 1) -> Mosquitto clinical broker",
           "messages_sent": int(len(ev)), "emergencies_sent": int((ev["type"] == "emergency").sum()),
           "messages_received": int(len(rx)), "messages_lost": lost,
           "reordered": int((np.diff(m["sched"].values[order]) < 0).sum()),
           "latency_ms": {p: round(float(np.percentile(lat, p)), 2) for p in (50, 95, 99, 100)},
           "features": diff, "max_rel_diff": max(d["rel_diff"] for d in diff.values())}
    out = Path("results/mqtt_check")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"replay_{a.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "features"}, indent=1))
    for c, d in sorted(diff.items(), key=lambda kv: -kv[1]["rel_diff"])[:8]:
        print(f"  {c:30s} {d['recorded']:.6g} {d['via_mqtt']:.6g} rel {d['rel_diff']:.2e}")


if __name__ == "__main__":
    main()
