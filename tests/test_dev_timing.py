"""The published Replay and Flood alert times match their recorded hash and row counts and load as emergencies."""
import hashlib
import json
from pathlib import Path

from bridgeguard import dev_timing

DATA = Path(__file__).resolve().parents[1] / "data"


def test_hash_and_counts():
    rec = json.loads((DATA / "dev_alert_times.json").read_text())
    assert hashlib.sha256((DATA / "dev_alert_times.csv.gz").read_bytes()).hexdigest() == rec["sha256"]
    a5 = dev_timing.emergencies("absent/attack5_interleaved.csv")
    a2 = dev_timing.emergencies("absent/attack2_interleaved.csv")
    assert len(a5) == rec["rows"]["A5-R"] and len(a2) == rec["rows"]["A2"]
    assert (a5["type"] == "emergency").all() and (a2["type"] == "emergency").all()
