#!/usr/bin/env python3
"""evidence_check.py - how much do genuine alerts and the bed's vital signs tell each other?

Reads the testbed zone files that testbed/generator.py writes and answers, on CLEAN Zones A and B only:
  1. evidence bits per alert for three monitor views: metadata only / one in-band bit per signal / full values
  2. how often one genuine alert would be called unsupported (the price in false alarms)
  3. how often a law-preserving forgery (the bed's own alerts, moved in time) passes, against the information floor
No attack file and no Zone C or D file is read. Zones C and D are closed looks.

Run from the repository root:
  python evidence_check.py --train testbed_data/zones/zone_A_events.csv.gz --test testbed_data/zones/zone_B_events.csv.gz

The in-band bit uses the NEWS2 bands of testbed/generator.py. The testbed raises its alerts from those same bands,
so a perfect score there is partly built in. The real test is a monitor whose alarm logic you did not write.
"""
import argparse, json, re
import numpy as np, pandas as pd
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier

BANDS = [("hr", "low", 40), ("hr", "high", 131), ("spo2", "low", 91), ("resp", "low", 8), ("resp", "high", 25)]
CLASS = {f"{s}_{d}": k for k, (s, d, _) in enumerate(BANDS)}
BIN, NB, KEEP = 10, 360, 0.02            # 10-s bins, bins per hour, share of empty bins used for fitting
VIEWS = ["metadata", "one bit per signal", "full values"]


def load(path, chunk=2_000_000):
    """Per bed: per-bin min and max of each signal, and the alerts as (bin, class)."""
    beds, t0 = {}, None
    num = {s: re.compile(rf'"{s}":\s*(-?[\d.]+)') for s in ("hr", "spo2", "resp")}
    for ch in pd.read_csv(path, usecols=["timestamp", "type", "topic", "message"], chunksize=chunk):
        t = pd.to_datetime(ch["timestamp"])
        t0 = t.iloc[0].floor("h") if t0 is None else t0
        b = ((t - t0).dt.total_seconds() // BIN).astype(int).values
        bed = ch["topic"].str.extract(r"bed(\d+)/")[0].astype(int).values
        emg = (ch["type"] == "emergency").values
        for d in np.unique(bed):
            B = beds.setdefault(int(d), {"parts": [], "alerts": []})
            m = (bed == d) & emg
            for j, msg in zip(b[m], ch["message"].values[m]):
                B["alerts"].append((int(j), CLASS[json.loads(msg)["alert"]]))
            m = (bed == d) & ~emg
            f = pd.DataFrame({s: pd.to_numeric(ch["message"][m].str.extract(p)[0]) for s, p in num.items()})
            B["parts"].append(f.groupby(b[m]).agg(["min", "max"]))
    out = []
    for d, B in sorted(beds.items()):
        g = pd.concat(B["parts"])
        g = g.groupby(level=0).agg({c: c[1] for c in g.columns})
        n = (max(g.index.max(), max((j for j, _ in B["alerts"]), default=0)) // NB + 1) * NB
        g = g.reindex(range(n))
        out.append({"bed": d, "n": n, "ev": {s: (g[(s, "min")].values, g[(s, "max")].values) for s in num},
                    "alerts": np.array(sorted(B["alerts"]), int).reshape(-1, 2), "seen": g.notna().any(axis=1).values})
    return out


def rmax(x, w):
    y = np.full_like(x, -np.inf)
    for l in range(1, w + 1):
        y[l:] = np.fmax(y[l:], x[:-l])
    y[np.isinf(y)] = np.nan
    return y


def table(bed, alerts, view):
    n, i, X, Y = bed["n"], np.arange(bed["n"]), [], []
    c = np.r_[0, np.cumsum(np.bincount(alerts[:, 0], minlength=n)[:n])]
    hour = c[i] - c[np.maximum(0, i - NB)]
    for k, (s, side, lim) in enumerate(BANDS):
        y = np.zeros(n, bool); y[alerts[alerts[:, 1] == k, 0]] = True
        idx = np.flatnonzero(y); last = np.full(n, 720.)
        if len(idx):
            p = np.searchsorted(idx, i, side="left") - 1
            last = np.where(p >= 0, np.minimum(i - idx[np.maximum(p, 0)], 720), 720).astype(float)
        cc = np.r_[0, np.cumsum(y)]
        F = [np.full(n, k, float), last, cc[i] - cc[np.maximum(0, i - 60)], cc[i] - cc[np.maximum(0, i - NB)], hour]
        if view != "metadata":
            lo, hi = bed["ev"][s]
            mx, mn, L = (hi, lo, lim) if side == "high" else (-lo, -hi, -lim)
            G = [mx, np.r_[mx[1:], np.nan], np.r_[np.nan, mx[:-1]], -rmax(-mn, 6), rmax(mx, 6)]
            if view == "one bit per signal":
                G = [np.where(np.isnan(g), np.nan, (g >= L).astype(float)) for g in G]
            F += G + [np.isnan(mx).astype(float)]
        X.append(np.column_stack(F)[bed["seen"]]); Y.append(y[bed["seen"]])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y)


def fit(beds, view, rng):
    Xs, Ys = [], []
    for b in beds:
        X, y = table(b, b["alerts"], view)
        keep = y | (rng.random(len(y)) < KEEP)
        Xs.append(X[keep]); Ys.append(y[keep])
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=.08, min_samples_leaf=40, l2_regularization=1.,
                                       categorical_features=[0], random_state=0).fit(np.concatenate(Xs), np.concatenate(Ys))

    def p(X):
        q = m.predict_proba(X)[:, 1]
        o = q / np.maximum(1 - q, 1e-12) * KEEP          # undo the subsampling of empty bins
        return np.clip(o / (1 + o), 1e-7, 1 - 1e-7)
    return p


def loglik(p, y):
    return np.where(y, np.log(p), np.log1p(-p)).sum()


def moved(bed, rng):
    """The bed's own alerts after a random circular shift: same alert law, no link to the patient."""
    a = bed["alerts"].copy()
    a[:, 0] = (a[:, 0] + rng.integers(2 * NB, bed["n"] - 2 * NB)) % bed["n"]
    a = a[bed["seen"][a[:, 0]]]
    return a[np.argsort(a[:, 0], kind="stable")]


def floor(nats, alpha):
    """Smallest pass probability allowed by kl(1 - alpha || P) <= I."""
    a = 1 - alpha
    f = lambda P: a * np.log(a / P) + alpha * np.log(alpha / (1 - P)) - nats
    return brentq(f, 1e-15, a) if f(1e-15) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--alpha", type=float, default=0.01, help="share of genuine alerts allowed to look unsupported")
    ap.add_argument("--out", default="evidence_check.json")
    a = ap.parse_args()
    if any(re.search(r"zone_[CD]", x) for x in (a.train, a.test)):
        raise SystemExit("Zones C and D are closed looks; use Zones A and B.")
    rng = np.random.default_rng(2028)
    A, B = load(a.train), load(a.test)
    P = {v: fit(A, v, rng) for v in VIEWS}
    forged = [moved(b, rng) for b in B]
    n_alerts = sum(len(b["alerts"]) for b in B)
    base = sum(loglik(P["metadata"](X), y) for X, y in (table(b, b["alerts"], "metadata") for b in B))
    res = {"beds": len(B), "test_alerts": n_alerts, "alpha": a.alpha, "views": {}}
    print(f"{n_alerts} genuine alerts on {len(B)} beds; alpha = {a.alpha}")
    for v in VIEWS:
        ll, genuine, fake = 0.0, [], []
        for b, f in zip(B, forged):
            X, y = table(b, b["alerts"], v); p = P[v](X); ll += loglik(p, y)
            Xm, _ = table(b, b["alerts"], "metadata"); genuine.append(np.log(p[y] / P["metadata"](Xm[y])))
            X, y = table(b, f, v); Xm, _ = table(b, f, "metadata"); fake.append(np.log(P[v](X[y]) / P["metadata"](Xm[y])))
        nats = max(0.0, (ll - base) / n_alerts)
        genuine, fake = np.concatenate(genuine), np.concatenate(fake)
        r = {"bits_per_alert": nats / np.log(2)}
        if v != "metadata":
            q = np.quantile(genuine, a.alpha)
            r.update(genuine_called_unsupported=float((genuine < q).mean()), forged_alerts_that_pass=float((fake >= q).mean()),
                     floor_on_passing=floor(nats, a.alpha))
        res["views"][v] = {k: round(float(x), 5) for k, x in r.items()}
        print(f"{v:20s}", res["views"][v])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
