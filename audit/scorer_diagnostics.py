"""Why LOF (per bed) and CUSUM detect so little. Fitting and calibration zones only (MIMIC A/B, VitalDB V-A/V-B).

Nothing is repaired and nothing is scored on Zones C, D or V-C. For each scorer the models are fitted exactly as in the
evaluations (same features, same fit split) and scored on the calibration zone. Writes results/audit/scorer_diagnostics.json.
"""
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
from bridgeguard import baselines as BL  # noqa: E402
from bridgeguard import perbed as PB  # noqa: E402
from bridgeguard.detector import matrix  # noqa: E402

L = lambda p: json.loads(Path(p).read_text())
cfg = yaml.safe_load(open("configs/protocol.yaml"))
ALPHA, NB = cfg["detector"]["alpha"], 4


def threshold(cal, alpha):
    """Smallest score that alarms: p = (1 + #{cal >= s}) / (n + 1) <= alpha needs #{cal >= s} <= K."""
    n = len(cal)
    K = int(np.floor(alpha * (n + 1))) - 1
    if K < 0:
        return float("inf"), K
    srt = np.sort(cal[np.isfinite(cal)])[::-1]
    return float(srt[K]), K                         # a score must exceed this value to alarm


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {p: float(np.percentile(x, p)) for p in (50, 90, 95, 99)} | {"max": float(x.max()), "n": int(len(x))}


def hours(path, sort_bed=False):
    h = pd.read_csv(path)
    return h.sort_values(["hour_index", "bed"], kind="stable") if sort_bed else h


SRC = {
    "MIMIC-III": {"ward_A": "testbed_data/windows/zone_A_hours.csv", "ward_B": "testbed_data/windows/zone_B_hours.csv",
                  "bed_A": "testbed_data/bedwindows/zone_A_hours.csv", "bed_B": "testbed_data/bedwindows/zone_B_hours.csv",
                  "ward_f": "results/testbed/selected_features.json", "bed_f": "results/perbed/selected_features.json",
                  "bed_cut": 1861, "rates": "results/vitaldb/design.json", "rates_key": "mimic_A"},
    "VitalDB": {"ward_A": "vitaldb_data/windows/zone_VA_hours.csv", "ward_B": "vitaldb_data/windows/zone_VB_hours.csv",
                "bed_A": "vitaldb_data/bedwindows/zone_VA_hours.csv", "bed_B": "vitaldb_data/bedwindows/zone_VB_hours.csv",
                "ward_f": "results/vitaldb/ward/selected_features.json", "bed_f": "results/vitaldb/bed/selected_features.json",
                "bed_cut": None, "rates": "results/vitaldb/design.json", "rates_key": "vitaldb_VA"},
}


def main():
    out = {"note": "fitting and calibration zones only; no test zone read", "LOF_per_bed": {}, "CUSUM": {}}
    imp = cfg["select"]["impute"]
    for src, s in SRC.items():
        # ---- LOF per bed, fitted as in the bed-level evaluation
        A, B = hours(s["bed_A"], True), hours(s["bed_B"], True)
        cut = s["bed_cut"]
        if cut is None:
            wa = hours(s["ward_A"])
            cut = int(wa["hour_index"].iloc[int(len(wa) * (1 - cfg["detector"]["holdout_frac"]))])
        fit = A[A["hour_index"] < cut]
        feats = L(s["bed_f"])["selected"]
        lof = PB.build("LOF", feats, imp, 0, cfg).fit(fit)
        cal = lof.score(B)
        thr, K = threshold(cal, ALPHA / NB)
        X = matrix(fit, feats, imp)
        uniq, counts = np.unique(X, axis=0, return_counts=True)
        k = 20
        out["LOF_per_bed"][src] = {
            "fit_bed_hours": int(len(fit)), "calibration_bed_hours": int(len(cal)),
            "calibration_score": q(cal), "share_of_calibration_scores_above_1e3": float((cal > 1e3).mean()),
            "alarm_threshold_score": thr, "calibration_scores_allowed_at_or_above": K,
            "fit_hours_with_an_exact_duplicate": int(counts[counts > 1].sum()),
            "largest_group_of_identical_fit_hours": int(counts.max()),
            "fit_hours_in_groups_larger_than_k": int(counts[counts > k].sum()),
            "groups_larger_than_k": int((counts > k).sum()), "lof_k": k,
            "reading": "an hour near a group of more than k identical fitting hours gets a near-zero reachability "
                       "distance for its neighbours, so LOF's ratio explodes; such scores fill the top of the calibration set"}
        # ---- CUSUM, ward and per bed
        for level in ("ward", "bed"):
            A = hours(s[f"{level}_A"], level == "bed")
            B = hours(s[f"{level}_B"], level == "bed")
            if level == "ward":
                fit = A.iloc[:int(len(A) * (1 - cfg["detector"]["holdout_frac"]))]
                m = BL.CUSUM().fit(fit)
                alpha = ALPHA
            else:
                fit = A[A["hour_index"] < cut]
                m = PB.BedCUSUM().fit(fit)
                alpha = ALPHA / NB
            cal = m.score(B)
            thr, K = threshold(cal, alpha)
            r = L(s["rates"])[s["rates_key"]]["attacks"]
            per_hour = {a: r[a]["injected_per_attacked_hour_median"] for a in ("A5-S", "A5-R", "A5-P", "A2")}
            out["CUSUM"][f"{src} {level}"] = {
                "fit_mean_alerts_per_hour": float(m.mu), "fit_sd": float(m.sd), "drift_k_sd": 0.5,
                "calibration_score": q(cal), "share_of_calibration_hours_with_positive_statistic": float((cal > 0).mean()),
                "alarm_threshold_statistic": thr,
                "statistic_added_per_attacked_hour_median": {a: round(v / m.sd, 3) for a, v in per_hour.items()},
                "attacked_hours_needed_from_zero_at_median_rate": {
                    a: (round(thr / (v / m.sd - 0.5), 1) if v / m.sd > 0.5 else "never (below the 0.5 sd drift)")
                    for a, v in per_hour.items()},
                "reading": "the statistic adds (rate - mean)/sd - 0.5 each hour and resets only at stream gaps; the alarm "
                           "threshold is set by the largest clean excursions in calibration"}
    Path("results/audit").mkdir(parents=True, exist_ok=True)
    Path("results/audit/scorer_diagnostics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
