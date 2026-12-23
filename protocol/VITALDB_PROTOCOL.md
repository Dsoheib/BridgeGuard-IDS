# Independent-source study (VitalDB): protocol

**Status.** The ward-level (Zone C) and bed-level (Zone D) MIMIC-III results are closed. This is a third study on a
second, independent data source. It repeats both analyses, unchanged, on new patients from another hospital, another
monitor vendor and another care setting, and it tests one prediction stated before the test data exist. This document
is written and committed using only the VitalDB case and track **metadata** (`https://api.vitaldb.net/cases`,
`https://api.vitaldb.net/trks`). No signal value of an eligible case has been read. One track of one ineligible case
(case 15, `Solar8000/HR`; no `RR_CO2` track) was read to confirm the file format (time in seconds, a sample about every 2 s).

## 1. Source and eligibility
- **Source:** VitalDB (Seoul National University Hospital), 6,388 non-cardiac surgical cases, open API. The case table
  and track table are hashed into `lockbox/vitaldb_metadata.json` before any track is fetched.
- **Signals:** `Solar8000/HR` → HR, `Solar8000/PLETH_SPO2` → SpO2, `Solar8000/RR_CO2` → respiration (capnography).
- **Eligible case:** all three tracks are listed in the track table (6,177 cases). Nothing else (department, duration,
  outcome, age) is used to include or exclude a case.
- **Missing values:** a sample that is absent, non-finite or ≤ 0 is treated as missing (a zero numeric is the monitor's
  "no measurement" value, not a reading). No other cleaning, smoothing or clipping.

## 2. Generator (same rules as the MIMIC testbed)
- Each track sample is placed on the second nearest its time stamp (the last sample wins within one second). Each second
  with at least one of the three signals present becomes one vitals message carrying the signals present.
- Emergencies use the same NEWS2 score-3 bands (HR ≤ 40 or ≥ 131, SpO2 ≤ 91, respiration ≤ 8 or ≥ 25), the same
  60 s re-arm and the same disarmed record start (`testbed/generator.py`, `band_entries`, `record_events`).
- A record is one case, from its first to its last present second. A subject's cases are played in case-id order.
- Four beds, records back to back with ≥ 1 h between records, one timeline, the all-beds-occupied cut, the same epoch.

## 3. Patients and zones
- **Unit:** the subject (`subjectid`); all cases of a subject stay in one zone.
- **Order:** eligible subjects shuffled with `numpy.random.default_rng(2026).permutation`, sorted by subject id first.
- **Zones by occupied hours, from metadata only:** walk the order and schedule each subject's cases with
  `generator.schedule()` using case lengths `caseend − casestart` from the case table. Zone **V-A** takes subjects until
  its all-beds-occupied prefix reaches **≥ 2,190 h**, then **V-B ≥ 498 h**, then **V-C ≥ 592 h**: the occupied hours of
  MIMIC Zones A, B and C. The lists are written to `lockbox/vitaldb_zones.json` before any track is fetched. If the
  generated cut differs from the metadata cut, the lists stay and the difference is reported.
- **Roles:** V-A feature selection, fitting, rank reference and attack payload pool; V-B calibration; V-C the single
  test zone, scored once at the ward level and once at the bed level.

## 4. Detectors (unchanged)
- Same windowing (60 min, 10 min stride, one grid for every class), same candidate features, same frozen label-free
  selection rule, same ten scorers and hyperparameters, same seeds (0 primary; 1, 2 spread), α = 0.05.
- **Ward level:** as the Zone C study (`protocol/TESTBED_SCORERS.md`): fit on the first 85% of V-A complete hours, rank reference
  the last 15%, conformal calibration on V-B complete hours.
- **Bed level:** as the Zone D study (`protocol/PERBED_PROTOCOL.md`, including its §7 amendments): bed windows, features selected on
  V-A bed windows of all beds pooled and sorted by window start, fit before the V-A ward-hour cut int(0.85 · V-A hours),
  calibration on pooled V-B bed-hours, bed alarm at p ≤ α/4, ward alarm if any bed alarms, detection only on the
  attacked bed.

## 5. Attacks (mechanisms unchanged)
- The six frozen mechanisms (Flood, Steady, Replay, Poisson, Mimic, Sparse; A2, A5-S, A5-R, A5-P, A5-M, A5-U), 30
  episodes per copy, 3 copies, the same modes and episode lengths. Replay and Flood keep the development-stream timing.
- Payload pool and Mimic segments come from **V-A**. Poisson's rate is the **V-A per-bed mean alert rate**, computed at
  the design step (as 6.77/h was on MIMIC Zone A). Sparse stays at 2.0/h; if the V-A per-bed mean is below 2.0/h,
  Sparse is reported but cannot be a replacement at a lower rate and is marked as such.
- Ward-level placement as Zone C (seed 2028); bed-level placement bed-first as Zone D (seed 2029).

## 6. Gates (one look on V-C)
- **G-VW (ward):** BridgeGuard seed 0, copy 0: Steady **and** Replay ≥ 24/30, and the one-sided exact binomial test of
  the clean ward-hour false-alarm rate (H0: rate ≤ 0.05, level 0.05) does not reject.
- **G-VB (bed):** the same on the attacked bed, bed alarm at p ≤ 0.0125, ward false-alarm test as in Zone D.
- Every scorer and every attack is reported with its chance level, as before. Seeds 1, 2 and copies 1, 2 are spread.

## 7. Pre-registered prediction (fixed on V-A at the design step, before V-C exists)
The MIMIC explanation is that a low-rate attack is invisible when the alert count of an attacked hour stays inside the
clean distribution. Stated as a rule and applied before V-C is generated:
- For each low-rate attack, simulate 2,000 episodes on V-A (as Table "attacks" on MIMIC) and take the median alert
  count of an attacked ward hour (ward level) and of an attacked bed-hour (bed level).
- **Predicted visible** (expected to reach 24/30 for at least one rate-sensitive scorer) if that median is above the
  95th percentile of clean V-A ward hours (bed-hours); **predicted invisible** (expected below 24/30 for every scorer)
  otherwise.
- The predictions and the numbers behind them are recorded in §9 and tagged before V-C is fetched. The result is
  reported as confirmed or refuted per attack and level. On MIMIC Zone A the same rule gives "invisible" for every
  low-rate attack; that check is post hoc and is reported as such.

## 8. Supervised reference (pre-registered here; exploratory on MIMIC)
The reviewed MQTT and IoMT detectors are supervised classifiers. To compare with that approach on the same data:
- **Model:** `RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed)` on the same
  selected features. No search.
- **Training labels:** V-A complete hours (bed-hours at bed level). Clean hours are label 0. Six attacks × 3 copies are
  injected into V-A with seed 2030 (ward) and 2031 (bed); hours overlapping an episode are label 1; non-overlapping hours
  of the injected copies are not used.
- **Calibration and scoring:** the attack probability is the score, with the same conformal p-value on V-B, the same α
  and the same detection rule. Not gated; reported beside the label-free scorers.
- **Reading, fixed now:** if the supervised reference also stays below 24/30 on Steady, the attack is not separable in
  these features; if it reaches 24/30, attack labels are what the label-free scorers lack.
- **MIMIC:** the same recipe (Zone A training with seeds 2030/2031, Zone B calibration) is scored once on Zones C and D
  after their closed looks. It is exploratory and reported as such.

## 9. Order of work
1. Commit this protocol and the `vitaldb` section of `configs/protocol.yaml`.
2. Hash the metadata; build the zone lists from metadata only; commit.
3. Fetch V-A and V-B tracks; generate; window (ward and bed); select; train; calibrate; compute the Poisson rate and the
   §7 predictions; train the §8 reference; record them in §10; commit.
4. Fetch V-C tracks; generate; inject; window; score once at both levels; commit.

## 10. Design result (V-A and V-B only; frozen before any V-C track is fetched)
- **Generated zones** (`lockbox/vitaldb_manifest.json`): V-A 2154.5 occupied hours (metadata 2191.2),
  14547 alerts; V-B 489.5 h (metadata 498.2), 3106 alerts. No case lacked signal.
- **Clean rates on V-A complete hours:** ward mean 6.75/h (median 6, p95 15.3);
  per bed mean 1.687/h (p95 6). MIMIC Zone A: ward 27.1/h, per bed 6.77/h.
- **Poisson rate:** 1.687/h (the V-A per-bed mean). Sparse at 2.0/h is **above** that mean, so on VitalDB Sparse
  replaces a bed's alerts with a slightly higher rate; it is reported and marked as such (§5).
- **Features** (frozen rule): ward 13 (consecutive_emergency_count, alert_rate_acceleration, freq_rolling_std_5w, n_messages, inter_interval_variance, inter_alert_interval_mean, regularity_coefficient, alert_frequency_per_hour, temporal_clustering_score, burst_score, topic_diversity, normal_emergency_ratio, payload_entropy); bed 13 (alert_rate_acceleration, temporal_clustering_score, inter_interval_variance, n_messages, regularity_coefficient, alert_frequency_per_hour, burst_score, topic_diversity, payload_entropy, consecutive_emergency_count, freq_rolling_std_5w, inter_alert_interval_mean, normal_emergency_ratio).
- **Fit / reference / calibration:** ward 1,830 / 324 / 489 hours; bed 3,705 / 682 / 1,041 bed-hours (cut at hour index 1830).
  Smallest p the V-B bed-hour ranks can return: 0.00768 (< 0.0125, so a bed alarm is attainable).
- **Supervised reference training sets:** ward 3802 hours (1648 attacked); bed 5596 bed-hours (1209 attacked).
- **Pre-registered predictions (§7, quantile 0.95):**

| Attack | Injected per attacked hour (median) | Attacked ward hour (median) | Ward prediction | Attacked bed-hour (median) | Bed prediction |
|---|---|---|---|---|---|
| A5-S | 7 | 12 | invisible | 8 | visible |
| A5-R | 5 | 12 | invisible | 7 | visible |
| A5-P | 1 | 7 | invisible | 2 | invisible |
| A5-M | 1 | 7 | invisible | 2 | invisible |
| A5-U | 1 | 6 | invisible | 2 | invisible |

  Ward p95 = 15.3; bed p95 = 6. **Steady and Replay are predicted visible at the bed level and
  invisible at the ward level; Poisson, Mimic and Sparse are predicted invisible at both.** The same rule on MIMIC Zone A
  (post hoc) gives invisible for every low-rate attack at both levels, which matches both closed MIMIC results.

## 11. V-C result (one look; `results/vitaldb/ward/eval_VC.json`, `results/vitaldb/bed/eval_VC.json`)
V-C: 581.5 occupied hours, 581 complete ward hours, 1,220 complete bed-hours. Seed 0, copy 0.
- **G-VW fails:** Steady **0/30**, Replay **12/30**. Calibration holds: 27/581 (4.6%, interval 3.1–6.7%, tail 0.678; rejects at ≥ 39).
  Best scorer: the rate threshold, Steady 12/30 and Replay 20/30. Every scorer detects 30/30 floods.
- **G-VB fails:** Steady **0/30**, Replay **15/30** (chances 0.6 and 0.5). Calibration holds: 9/553 ward hours (tail 1.0;
  rejects at ≥ 37); per-slot bed-hour rates 0.97%, 0%, 1.34%, 0.64%. Best scorers: KitNET Steady 6/30, kNN and ECOD
  Replay 19/30. Floods 29–30/30 except LSTM-AE 11/30 and LOF 0/30 at the bed level.
- **Spread** (BridgeGuard, 3 seeds × 3 copies): ward Steady 0–2, Replay 9–14; bed Steady 0–2, Replay 11–19.
- **Predictions (§7):** ward level, every low-rate attack predicted invisible: **confirmed** (no scorer reaches 24/30).
  Bed level, Poisson, Mimic, Sparse predicted invisible: **confirmed**. Bed level, Steady and Replay predicted visible:
  **refuted** (best 6/30 and 19/30). Post hoc reading, not part of the rule: the rule compared the attacked median with
  the clean 95th percentile, while a bed alarm needs p ≤ 0.0125, i.e. a score beyond about the 98.75th percentile of
  clean bed-hours, and the scorers combine 13 features rather than the alert count alone.
- **Supervised reference (§8):** ward Steady **29/30**, Replay 20/30, false alarms 19/581; bed Steady **30/30**,
  Replay 23/30, 21/553 ward hours. With attack labels, the steady forgery is separable in the same features on this
  source; without labels, no scorer finds it. On MIMIC (exploratory) the same reference reaches Steady 16/30 (ward) and
  18/30 (bed), with 45/592 ward false alarms (calibration rejected at ≥ 40).
- **Status:** closed. This is the third pre-registered result.
