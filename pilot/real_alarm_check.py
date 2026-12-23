#!/usr/bin/env python3
"""real_alarm_check.py - are REAL bedside-monitor alarms supported by the vital signs recorded beside them?

Data: MIMIC Database (PhysioNet, open access). Each .txt segment lists the vital signs and the alarm text, about one
reading per 1.024 s, for example:   HR 131   /   ABP 66 93 57   /   ALARM ** HR 146 > 120
Only limit alarms ("signal value > limit" or "signal value < limit") are used. Rhythm alarms need the ECG.

Two questions, asked of every alarm when it starts:
  GENUINE  does the recorded signal support it?   (beyond the printed limit, and the printed value matches)
  FORGED   would the same text pass if it were sent to the same patient at a random other time?

The support rule is chosen on half of the pilot patients and reported on the other half.

  python real_alarm_check.py --fetch            # downloads the pilot patients, then runs the check
  python real_alarm_check.py                    # runs the check on files already downloaded

Recordings of the same person are kept together (groups from the database's index page). Only 20 patients are used:
first those whose files were already looked at while planning, then a draw with a fixed seed.
Do not open the other patients: they are the final test of Study 3.
"""
import argparse, json, random, re, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = "https://physionet.org/files/mimicdb/1.0.0/"
SEED, STEP = 2029, 1.024
ALIAS = {"TACHY": "HR", "BRADY": "HR"}
ZERO_IS_MISSING = {"HR", "PULSE", "SpO2"}
LIMIT = re.compile(r"^\**\s*([A-Za-z][A-Za-z0-9]*)\s+(-?\d+(?:\.\d+)?)\s*([<>])\s*(-?\d+(?:\.\d+)?)\s*$")
VITAL = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\s+(-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?){0,2})\s*$")
GROUPS = """039 041|052 054|208 209 210|214 215|216 218 219|220 221|230 231|241 242|252 253 254|259 260|262 453 454|
267 268 467|269 271|401 403|408 409|413 414|431 432|440 441 442|443 444|450 451|464 465|485 486"""
SUBJECT = {r: g.split()[0] for g in GROUPS.replace("\n", "").split("|") for r in g.split()}      # recording -> patient
NO_ALARMS = {"032", "033", "037", "039"}                                    # patients recorded without an alarm log
SEEN = ["055", "208", "212", "216", "220", "230", "237", "413"]             # patients looked at while planning
NEW_AFTER = 5            # an alarm is new if the same one was absent for the previous 5 readings
TRIES = 20               # random forged times per genuine alarm


# ---------------------------------------------------------------- download
def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError:
            if k == 4:
                raise


def fetch(root, n, base):
    recs = sorted(set(re.findall(r'href="(\d{3})/"', get(base).decode("utf-8", "replace"))))
    if not recs:
        raise SystemExit("No recording folders found at " + base)
    by = defaultdict(list)
    for r in recs:
        by[SUBJECT.get(r, r)].append(r)
    subj = [x for x in sorted(by) if x not in NO_ALARMS]
    rest = [x for x in subj if x not in SEEN]
    random.Random(SEED).shuffle(rest)
    order = [x for x in SEEN if x in by] + rest
    pilot, untouched = order[:n], order[n:]
    root.mkdir(parents=True, exist_ok=True)
    (root / "pilot_patients.json").write_text(json.dumps({"seed": SEED, "pilot": {x: by[x] for x in pilot},
                                                          "untouched": {x: by[x] for x in untouched}}, indent=1))
    print(f"{len(pilot)} pilot patients, {len(untouched)} left untouched for the final test")
    for rec in [r for x in pilot for r in by[x]]:
        d = root / rec
        d.mkdir(exist_ok=True)
        files = sorted(set(re.findall(rf'href="({rec}\d{{5}}\.txt)"', get(f"{base}{rec}/").decode("utf-8", "replace"))))

        def one(f):
            p = d / f
            if not p.exists():
                p.write_bytes(get(f"{base}{rec}/{f}"))
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, files))
        print(f"{rec}: {len(files)} segments", flush=True)


# ---------------------------------------------------------------- reading
def parse(text):
    """One segment -> (start time, list of readings). A reading ends when a vital sign appears a second time."""
    lines = text.splitlines()
    m = re.match(r"\[(\d\d:\d\d:\d\d \d\d/\d\d/\d{4})\]", lines[0]) if lines else None
    start = datetime.strptime(m.group(1), "%H:%M:%S %d/%m/%Y") if m else None
    out, cur = [], {"v": {}, "a": []}
    for ln in lines[1:]:
        kind, _, rest = " ".join(ln.split()).partition(" ")
        if kind == "ALARM":
            a = LIMIT.match(rest.strip())
            if a:
                cur["a"].append((a.group(1), float(a.group(2)), a.group(3), float(a.group(4))))
            continue
        if kind == "INOP":
            continue
        q = VITAL.match(" ".join(ln.split()))
        if not q:
            continue
        s = q.group(1)
        if s in cur["v"]:
            out.append(cur)
            cur = {"v": {}, "a": []}
        cur["v"][s] = [float(x) for x in q.group(2).split()]
    if cur["v"]:
        out.append(cur)
    return start, out


def runs(folder):
    """Continuous stretches of one patient; a new stretch starts at any time gap over 30 s."""
    res, end = [], None
    for f in sorted(folder.glob("*.txt")):
        start, r = parse(f.read_text(errors="replace"))
        if not r or start is None:
            continue
        if not res or abs((start - end[0]).total_seconds() - end[1] * STEP) > 30:
            res.append([])
        res[-1] += r
        end = (start, len(r))
    return res


def series(run, sig, comp):
    x = np.full(len(run), np.nan)
    for i, r in enumerate(run):
        v = r["v"].get(sig)
        if v and comp < len(v) and not (v[comp] == 0 and sig in ZERO_IS_MISSING):
            x[i] = v[comp]
    return x


def onsets(run):
    """First reading of each limit alarm: (index, signal, value, side, limit), and all readings with that alarm."""
    last, on, busy = {}, [], defaultdict(list)
    for i, r in enumerate(run):
        for name, m, side, n in r["a"]:
            k = (ALIAS.get(name, name), side)
            busy[k].append(i)
            if i - last.get(k, -10**9) > NEW_AFTER:
                on.append((i, k[0], m, side, n))
            last[k] = i
    return on, busy


# ---------------------------------------------------------------- the support rule
def supported(x, i, m, side, n, W, tol):
    """(crossed, matched): the signal went beyond the limit in the last W readings; its extreme there equals m."""
    w = x[max(0, i - W + 1):i + 1]
    w = w[~np.isnan(w)]
    if not len(w):
        return False, False
    e = w.max() if side == ">" else w.min()
    crossed = e > n if side == ">" else e < n
    return bool(crossed), bool(crossed and abs(e - m) <= tol)


def collect(folder, rng):
    """All alarm starts of one patient, each with random forged times."""
    ev = []
    for run in runs(folder):
        on, busy = onsets(run)
        for i, sig, m, side, n in on:
            if i < 60:
                continue                                   # not enough history in this stretch
            b = np.array(busy[(sig, side)])
            free = np.ones(len(run), bool)
            free[:60] = False
            for j in b:
                free[max(0, j - 60):j + 61] = False        # a forged time is over a minute from the same real alarm
            f = np.flatnonzero(free)
            ev.append((run, i, sig, m, side, n, rng.choice(f, min(TRIES, len(f)), replace=False) if len(f) else []))
    return ev


def rate(events, rule, cache):
    comp, W, tol = rule
    G, F = [], []
    for run, i, sig, m, side, n, fake in events:
        key = (id(run), sig, comp)
        if key not in cache:
            cache[key] = series(run, sig, comp if len(next((r["v"][sig] for r in run if sig in r["v"]), [0])) > 1 else 0)
        x = cache[key]
        G.append(supported(x, i, m, side, n, W, tol))
        F += [supported(x, j, m, side, n, W, tol) for j in fake]
    return np.array(G, float).reshape(-1, 2), np.array(F, float).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mimicdb_pilot")
    ap.add_argument("--patients", type=int, default=20)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--base", default=BASE, help=argparse.SUPPRESS)
    a = ap.parse_args()
    root = Path(a.data)
    if a.fetch:
        fetch(root, a.patients, a.base)
    rng = np.random.default_rng(SEED)
    P = defaultdict(list)
    for d in sorted(root.iterdir()):
        if d.is_dir():
            P[SUBJECT.get(d.name, d.name)] += collect(d, rng)
    P = {k: v for k, v in P.items() if v}
    names = sorted(P)
    if len(names) < 4:
        raise SystemExit(f"Only {len(names)} patients have limit alarms; download more with --fetch.")
    random.Random(SEED).shuffle(names)
    dev, test = names[::2], names[1::2]
    cache = {}

    # choose the rule on half of the patients, each patient counting equally
    best = None
    for comp in (0, 1, 2):
        for W in (10, 12, 15, 20, 30):
            for tol in (0, 1, 2):
                g, f = zip(*(rate(P[p], (comp, W, tol), cache) for p in dev))
                s = np.mean([x[:, 1].mean() for x in g]) - np.mean([x[:, 1].mean() for x in f if len(x)] or [0])
                if best is None or s > best[0]:
                    best = (s, (comp, W, tol))
    rule = best[1]

    rows, by = [], defaultdict(lambda: [[], []])
    for p in test:
        g, f = rate(P[p], rule, cache)
        rows.append((g[:, 0].mean(), g[:, 1].mean(), f[:, 0].mean() if len(f) else np.nan, f[:, 1].mean() if len(f) else np.nan, len(g)))
        for e in P[p]:
            gg, ff = rate([e], rule, cache)
            by[f"{e[2]} {e[4]}"][0].append(gg[0]); by[f"{e[2]} {e[4]}"][1] += list(ff)
    R = np.array([r[:4] for r in rows])
    boot = np.array([np.nanmean(R[rng.integers(len(R), size=len(R))], axis=0) for _ in range(5000)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    mean = np.nanmean(R, axis=0)

    print(f"\nRule chosen on {len(dev)} patients: pressure value {('mean', 'systolic', 'diastolic')[rule[0]]}, "
          f"last {rule[1]} readings, tolerance {rule[2]}")
    print(f"Reported on {len(test)} other patients, {sum(r[4] for r in rows)} alarm starts, each patient counting equally\n")
    for j, t in enumerate(("genuine: signal beyond the limit", "genuine: limit and value both match",
                           "forged:  signal beyond the limit", "forged:  limit and value both match")):
        print(f"  {t:38s} {mean[j]:6.1%}   95% interval {lo[j]:.1%} to {hi[j]:.1%}")
    print("\n  alarm      starts   genuine supported   forged passes")
    for k, (g, f) in sorted(by.items(), key=lambda kv: -len(kv[1][0])):
        g, f = np.array(g), np.array(f)
        print(f"  {k:9s} {len(g):7d}   {g[:, 1].mean():17.1%}   {(f[:, 1].mean() if len(f) else float('nan')):13.1%}")
    ok, bad = mean[1] >= .90 and mean[3] <= .05, mean[1] < .75 or mean[3] > .20
    verdict = "GO: plan Study 3" if ok else "STOP: publish the negative paper alone" if bad else "UNCLEAR: look at the failures first"
    print(f"\n{verdict}   (go: genuine at least 90% and forged at most 5%; stop: genuine under 75% or forged over 20%)")
    json.dump({"rule": {"component": rule[0], "window": rule[1], "tolerance": rule[2]}, "dev": dev, "test": test,
               "mean": mean.tolist(), "ci_low": lo.tolist(), "ci_high": hi.tolist(), "verdict": verdict,
               "per_patient": {p: list(map(float, r)) for p, r in zip(test, rows)}}, open("real_alarm_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
