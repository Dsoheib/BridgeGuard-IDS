#!/usr/bin/env python3
"""real_alarm_check_v2.py - repaired version of the real-alarm pilot check. The cut-offs are the same as in version 1.

Why there is a version 2: version 1 returned STOP on the 20 pilot patients. That result stands and must be reported.
Two faults were then found in the checker, by reading pilot files only:
  - it used one pressure value (systolic) for every patient, but the monitored value differs between patients;
  - it dropped pressure lines that print a single number.
Two limits of the rule are also lifted: the alarm may refer to a long excursion, not only to the last few readings,
and the value may be printed up to two readings before the vital sign it refers to.
Every repair is applied to forged alarms too, so a looser rule pays for itself in the "forged" column.

  python real_alarm_check_v2.py --data mimicdb_pilot      # step 1: the 20 pilot patients (development, not proof)
  python real_alarm_check_v2.py --data mimicdb_pilot --confirm
        # step 2: only if step 1 says GO. Downloads 12 NEW patients and scores the frozen rule on them ONCE.
        # The remaining 22 patients stay unopened for Study 3.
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



# ---------------------------------------------------------------- the support rule, version 2
STEPS = ["v1 rule: systolic only", "+ any of mean, systolic, diastolic", "+ single-number pressure lines",
         "+ whole excursion, not only recent readings", "+ two readings of timing slack"]
PRESSURE = {"ABP", "ART", "PAP", "NBP", "UAP", "UVP", "CVP", "ICP", "LAP"}


def matrix(run, sig):
    """Readings x 3 (mean, systolic, diastolic); other signals use column 0. Second array: the line had one number."""
    X, single = np.full((len(run), 3), np.nan), np.zeros(len(run), bool)
    for i, r in enumerate(run):
        v = r["v"].get(sig)
        if v:
            for c, z in enumerate(v[:3]):
                if not (z == 0 and sig in ZERO_IS_MISSING):
                    X[i, c] = z
            single[i] = len(v) == 1
    return X, single


def explain(X, single, triple, i, m, side, n, W, tol, step):
    """(series recorded, beyond the limit, value matches) for one alarm text at reading i, under repair level `step`."""
    cols = [0] if not triple else [1] if step == 0 else [0, 1, 2]
    slack = 2 if step >= 4 else 0
    any_series = any_cross = False
    for c in cols:
        x = X[max(0, i - 600):i + slack + 1, c].copy()
        if triple and step < 2:
            x[single[max(0, i - 600):i + slack + 1]] = np.nan
        here = len(x) - 1 - (min(len(X) - 1, i + slack) - i)          # position of reading i inside x
        ok = ~np.isnan(x)
        a = max(0, here - W + 1)
        if not ok[a:].any():
            continue
        any_series = True
        beyond = ok & ((x > n) if side == ">" else (x < n))
        if not beyond[a:].any():
            continue
        any_cross = True
        starts = [a]
        if step >= 3:                                                  # walk back to where the excursion began
            j, gap, first = here, 0, here
            while j >= 0 and gap <= 3:
                if beyond[j]:
                    first, gap = j, 0
                else:
                    gap += 1
                j -= 1
            starts.append(first)
        for st in set(starts):
            for end in range(here - (1 if step >= 4 else 0), len(x)):
                w = x[st:end + 1]
                w = w[~np.isnan(w)]
                if len(w):
                    e = w.max() if side == ">" else w.min()
                    if abs(e - m) <= tol and (e > n if side == ">" else e < n):
                        return True, True, True
    return any_series, any_cross, False


def collect(folder, rng):
    ev = []
    for run in runs(folder):
        on, busy = onsets(run)
        cache = {}
        for i, sig, m, side, n in on:
            if i < 60:
                continue
            free = np.ones(len(run), bool)
            free[:60] = False
            for j in busy[(sig, side)]:
                free[max(0, j - 60):j + 61] = False
            f = np.flatnonzero(free)
            if sig not in cache:
                X, single = matrix(run, sig)
                cache[sig] = (X, single, sig in PRESSURE and bool((~np.isnan(X[:, 1])).any()))
            ev.append((*cache[sig], i, sig, m, side, n, rng.choice(f, min(TRIES, len(f)), replace=False) if len(f) else []))
    return ev


def load(root, names, rng):
    P = defaultdict(list)
    for d in sorted(root.iterdir()):
        if d.is_dir() and SUBJECT.get(d.name, d.name) in names:
            P[SUBJECT.get(d.name, d.name)] += collect(d, rng)
    return {k: v for k, v in P.items() if v}


def score(P, W, tol, step):
    """Per patient: share of genuine alarms supported, share of forged ones that pass."""
    out = {}
    for p, ev in P.items():
        g = [explain(X, s, t, i, m, side, n, W, tol, step)[2] for X, s, t, i, _, m, side, n, _f in ev]
        f = [explain(X, s, t, j, m, side, n, W, tol, step)[2] for X, s, t, _i, _, m, side, n, fk in ev for j in fk]
        out[p] = (np.mean(g), np.mean(f) if f else np.nan, len(g))
    return out


def summary(res, rng):
    R = np.array([r[:2] for r in res.values()], float)
    b = np.array([np.nanmean(R[rng.integers(len(R), size=len(R))], axis=0) for _ in range(5000)])
    return np.nanmean(R, axis=0), np.nanpercentile(b, [2.5, 97.5], axis=0)


def verdict(g, f):
    return "GO" if g >= .90 and f <= .05 else "STOP" if g < .75 or f > .20 else "UNCLEAR"


def report(P, W, tol, rng, title):
    res = score(P, W, tol, 4)
    m, ci = summary(res, rng)
    print(f"\n{title}: {len(P)} patients, {sum(r[2] for r in res.values())} alarm starts, each patient counting equally")
    print(f"  genuine alarms supported  {m[0]:6.1%}   95% interval {ci[0][0]:.1%} to {ci[1][0]:.1%}")
    print(f"  forged alarms that pass   {m[1]:6.1%}   95% interval {ci[0][1]:.1%} to {ci[1][1]:.1%}")
    by = defaultdict(lambda: [0, 0, 0, 0])
    for ev in P.values():
        for X, s, t, i, sig, mm, side, n, _ in ev:
            a, b, c = explain(X, s, t, i, mm, side, n, W, tol, 4)
            by[f"{sig} {side}"][3 if c else 2 if b else 1 if a else 0] += 1
    print("\n  alarm     starts  supported  value differs  never beyond limit  signal not recorded")
    for k, (z, o, v, ok) in sorted(by.items(), key=lambda kv: -sum(kv[1])):
        t = z + o + v + ok
        print(f"  {k:8s} {t:7d} {ok / t:9.1%} {v:14d} {o:19d} {z:20d}")
    print("\n  patient   starts  genuine  forged")
    for p, r in sorted(res.items(), key=lambda kv: kv[1][0]):
        print(f"  {p:8s} {r[2]:7d} {r[0]:8.1%} {r[1]:7.1%}")
    v = verdict(*m)
    print(f"\n{v}   (same cut-offs as version 1: GO at 90% genuine and 5% forged; STOP under 75% or over 20%)")
    return {"mean": m.tolist(), "ci": ci.tolist(), "verdict": v, "per_patient": {p: list(map(float, r)) for p, r in res.items()},
            "by_alarm": {k: dict(zip(("not_recorded", "never_beyond", "value_differs", "supported"), v)) for k, v in by.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mimicdb_pilot")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--new", type=int, default=12, help=argparse.SUPPRESS)
    ap.add_argument("--base", default=BASE, help=argparse.SUPPRESS)
    a = ap.parse_args()
    root, rng = Path(a.data), np.random.default_rng(SEED)
    plan = json.loads((root / "pilot_patients.json").read_text())
    rule_file, done = root / "rule_v2.json", root / "confirm_v2.json"

    if a.confirm:
        if done.exists():
            raise SystemExit(f"The confirmation was already scored once ({done}). It is not repeated.")
        if not rule_file.exists() or json.loads(rule_file.read_text())["verdict"] != "GO":
            raise SystemExit("Step 1 did not end in GO, so the new patients stay unopened.")
        rule = json.loads(rule_file.read_text())
        names = list(plan["untouched"])[:a.new]
        for rec in [r for x in names for r in plan["untouched"][x]]:
            d = root / rec
            d.mkdir(exist_ok=True)
            files = sorted(set(re.findall(rf'href="({rec}\d{{5}}\.txt)"', get(f"{a.base}{rec}/").decode("utf-8", "replace"))))

            def one(f):
                if not (d / f).exists():
                    (d / f).write_bytes(get(f"{a.base}{rec}/{f}"))
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(one, files))
            print(f"{rec}: {len(files)} segments", flush=True)
        P = load(root, set(names), rng)
        out = report(P, rule["window"], rule["tolerance"], rng, "CONFIRMATION on new patients, frozen rule")
        done.write_text(json.dumps({"rule": rule, "patients": names, **out}, indent=1))
        return

    P = load(root, set(plan["pilot"]), rng)
    best = None
    for W in (12, 20, 30):
        for tol in (0, 1, 2):
            m = np.nanmean(np.array([r[:2] for r in score(P, W, tol, 4).values()]), axis=0)
            if best is None or m[0] - m[1] > best[0] + 1e-9:
                best = (m[0] - m[1], W, tol)
    _, W, tol = best
    print(f"Rule: last {W} readings or the whole excursion, tolerance {tol}")
    print("\nWhat each repair changes (all pilot patients)          genuine   forged")
    steps = {}
    for k, name in enumerate(STEPS):
        m = np.nanmean(np.array([r[:2] for r in score(P, W, tol, k).values()]), axis=0)
        steps[name] = m.tolist()
        print(f"  {name:50s} {m[0]:7.1%}  {m[1]:7.1%}")
    out = report(P, W, tol, rng, "PILOT (development: the rule was repaired on these patients)")
    rule_file.write_text(json.dumps({"window": W, "tolerance": tol, "steps": steps, **out}, indent=1))
    print("A GO here is not evidence yet. Run --confirm once." if out["verdict"] == "GO" else
          "Do not repair the rule again. Report both pilot runs.")


if __name__ == "__main__":
    main()
