"""(Added after the looks.) How large a Mimic effect could the above-chance test miss?

For each study, take the median chance level of the ten label-free Mimic cells (results/audit/above_chance.json). The
smallest count k that the test would call above chance at the strictest Holm step (0.05/50) is found from the same
binomial; the episode detection rate q at which a scorer reaches k with probability 0.8 is reported.
Writes results/audit/mimic_power.json.
"""
import json
from pathlib import Path
from statistics import median

from scipy.stats import binom

N, LEVEL, POWER = 30, 0.05 / 50, 0.8
ac = json.loads(Path("results/audit/above_chance.json").read_text())["studies"]
out = {"status": "added after the looks", "level": LEVEL, "power": POWER, "studies": {}}
for name, st in ac.items():
    c = median(x["chance"] for x in st["cells"] if x["attack"] == "A5-M")
    k = next(k for k in range(1, N + 1) if binom.sf(k - 1, N, c / N) <= LEVEL)
    q = next(i / 1000 for i in range(1, 1001) if binom.sf(k - 1, N, i / 1000) >= POWER)
    out["studies"][name] = {"median_chance": c, "k_needed": k, "rate_for_80pct_power": q}
Path("results/audit/mimic_power.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
