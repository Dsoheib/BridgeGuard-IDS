# BridgeGuard: forged clinical alerts at hospital MQTT bridges

This repository holds the code, configuration, injection records and protocol documents of the study *Forged
clinical alerts at hospital MQTT bridges: what label-free monitoring detects and what it misses* (Cherih, Sabri,
Kazar).

The question is whether a label-free behavioral monitor at an MQTT bridge can see one bedside device adding false
emergency alerts, or replacing real ones, at a rate that looks ordinary, and, if not, whether attack labels help. Ten
label-free scorers are evaluated: BridgeGuard (fixed-grid windows, label-free feature selection, an isolation-forest
rank and a conformal p-value) and nine baselines (raw isolation forest, OCSVM, LOF, kNN, ECOD, a calibrated rate
threshold, CUSUM, KitNET and an LSTM sequence autoencoder). Two sources are used: MIMIC-III intensive-care numerics and
VitalDB surgical numerics. The criterion, fixed before the test zones were read, is at least 24 of 30 episodes on both
Steady and Replay with the clean false-alarm rate not rejected by an exact binomial test at 5%.

| Study | Source, test zone | Clean false alarms (BridgeGuard) | Steady | Replay | Criterion |
|---|---|---|---|---|---|
| Ward level | MIMIC-III, Zone C | 19 / 592 hours | 2 / 30 | 9 / 30 | not met |
| Bed level | MIMIC-III, Zone D | 22 / 639 ward hours | 0 / 30 | 10 / 30 | not met |
| Ward level | VitalDB, V-C | 27 / 581 hours | 0 / 30 | 12 / 30 | not met |
| Bed level | VitalDB, V-C | 9 / 553 ward hours | 0 / 30 | 15 / 30 | not met |

No label-free scorer's false-alarm test is rejected, and all scorers but two per bed on VitalDB (LOF and the LSTM
autoencoder) catch at least 26 of 30 floods in every run. No scorer meets the criterion in any of the 252 distinct
runs (`audit/criterion_check.py`); over all runs, Steady reaches at most 17 of 30 and Replay 25. On VitalDB, a
prediction fixed in advance (Steady and Replay visible per bed on the quieter background) is refuted. A supervised
random forest trained with attack labels on the same features detects Steady on 29/30 (ward) and 30/30 (bed) VitalDB
episodes in the primary runs (29–30 per bed over all runs) and 12–18/30 per bed on MIMIC-III (exploratory), without
meeting the criterion; trained on the other five
attacks only, it detects 0/30 per bed on VitalDB and 4/30 on MIMIC-III (exploratory, calibration zones). Against
Mimic, alerts copied from another real bed, no label-free scorer is above chance (Holm-corrected, primary runs); with 30
episodes this test has 80% power only for detection rates of about 21–43% (`audit/mimic_power.py`).

In an exploratory sweep on the calibration zones (`audit/steady_sweep.py`, design note
`protocol/STEADY_SWEEP_DESIGN.md`), the calibrated alert-rate rule detects at least 24 of 30 Steady episodes from 16 alerts per hour
on VitalDB and from 32 on MIMIC-III, at both levels and every higher rate; the tested attack adds 8. Thresholds there
are calibrated on the same zone (seed 0, one placement), so this is Steady only and not a test-zone result.

The protocol documents call their results "pre-registered" in the sense that each was fixed and committed in the
authors' own repository before the data it governs were read. This public history does not show that order: each study's protocol documents and
results arrive in the same commit (MIMIC-III on 18 November 2026, VitalDB on 23 December 2026). The order rests on the
commit times and tags of the authors' private repository and on their statement. They were not registered with a public registry in
advance; the paper says "fixed before the test zones were read".

## Testbed

The testbed replays the 1 Hz numerics of the MIMIC-III Waveform Database Matched Subset (PhysioNet, Open Database
License; no credentials needed) through four concurrent beds. An emergency is raised when a sample enters a NEWS2
score-3 band. Patients are split by seeded order, from record headers only, into disjoint zones:

| Zone | Patients | Use |
|---|---|---|
| A | 120 | feature selection, fitting, rank reference |
| B | 40 | conformal calibration |
| C | 41 | ward-level test (hashed and locked before scoring) |
| D | 33 | bed-level test (drawn after the Zone C look, under its own protocol) |

A second source, VitalDB (Seoul National University Hospital, 6,388 surgical cases, CC BY 4.0), drives the same
generator. Its subjects are split, from case metadata only, into zones matching the occupied hours of A, B and C:

| Zone | Subjects | Cases | Use |
|---|---|---|---|
| V-A | 2,014 | 2,126 | feature selection, fitting, rank reference, supervised training |
| V-B | 444 | 463 | conformal calibration |
| V-C | 542 | 557 | ward-level and bed-level test (fetched only after the design was frozen) |

A real-MQTT check (`mqtt_check/replay.py`) publishes one hour of each source through a Mosquitto ward broker, a bridge
and a second broker; no message is lost or reordered, and the detector features change by at most 2e-5 (relative).

The data are regenerated from PhysioNet and VitalDB by the scripts and are not versioned. The hashes of every generated zone and
injection file are in `lockbox/`.

## Protocol

Each protocol document fixes its rules before the data they govern are read:

| Document | What it fixes |
|---|---|
| `protocol/PROTOCOL.md` | Score, complete-hour grid, alpha = 0.05, gates, and the calibration amendment with the original verdict kept |
| `protocol/TESTBED_SCORERS.md` | Testbed scorer list, generator rules and the six attack mechanisms, before Zones B and C existed |
| `protocol/PERBED_PROTOCOL.md` | Bed-level unit, Zone D rule and design, fixed on Zones A and B only |
| `protocol/VITALDB_PROTOCOL.md` | Second source, zones from metadata, prediction rule, supervised reference; design fixed on V-A and V-B |
| `configs/protocol.yaml` | Every parameter |

## Names in the paper and in the files

| Paper | Result files and protocol documents |
|---|---|
| Flood | A2 |
| Steady | A5-S |
| Replay | A5-R |
| Poisson | A5-P |
| Mimic | A5-M |
| Sparse | A5-U |
| BridgeGuard | `BridgeGuard (IF rank)` |

## Layout

| Path | Contents |
|---|---|
| `bridgeguard/` | Label firewall, zones and lock box, windowing and features, label-free selection, detector, baselines, injection, evaluation |
| `testbed/` | MIMIC-III fetch, zone assignment, generator, windowing, ward-level and bed-level runners |
| `vitaldb/` | VitalDB zones (metadata only), track fetch, generator, ward- and bed-level runner, supervised reference |
| `mqtt_check/` | Real-broker replay of one hour through a Mosquitto bridge |
| `audit/` | Checks added after the looks: full criterion over every run, above-chance tests with Holm correction, LOF and CUSUM diagnostics, the forest on all six attacks, and the exploratory forest transfer and leave-one-out analyses |
| `pilot/` | Exploratory pilot of a check of alerts against vital signs (MIMIC Database, 20 patients); see the paper, Section 7 |
| `run_dev.py` | Development run on the low-background simulated stream |
| `data/` | Alert times of the authors' own simulated development stream, used for Replay and Flood timing (`data/DEV_TIMING.md`) |
| `configs/protocol.yaml` | Every parameter of the protocol |
| `lockbox/` | Zone lists, data manifests and hashes, injection records |
| `results/` | `testbed/` (ward level), `perbed/` (bed level), `vitaldb/` (both levels), `supervised_mimic/`, `mqtt_check/`, `audit/`, `study3_pilot/`, `dev/` (development run) |
| `protocol/` | Protocol documents, and the two design notes of the exploratory forest analyses, each committed before its run |
| `paper/` | `make_tables.py` and `make_figures.py`, which write every table, number and figure of the paper |
| `tests/` | Label-leakage, zone, generator, injection, baseline and bed-level tests |

## Reproducing

Python 3.13; dependencies are in `requirements.txt`. Run from the repository root.

```
python -m pytest -q tests
python paper/make_tables.py       # paper/tables/*.tex and paper/numbers.tex from results/, lockbox/ and configs/
python paper/make_figures.py      # paper/figures/*.pdf (the rate figure also reads the generated Zone A events)
python audit/criterion_check.py   # reads results/ only
python audit/above_chance.py      # reads results/ only
```

`audit/scorer_diagnostics.py`, `audit/forest_transfer.py` (and `audit/forest_transfer.py loo`), `audit/forest_all_attacks.py`
and `vitaldb/sampling.py` read the generated fitting and calibration zones, so they run after the testbed is
regenerated; none of them reads a test zone.

The step-by-step commands for the testbed, both studies and the development run are in
[`REPRODUCE.md`](REPRODUCE.md).

## License

The MIT licence (`LICENSE`) covers the code only. Files derived from the MIMIC-III Waveform Database Matched Subset
(zone lists, manifests and measurements in `lockbox/`, `testbed/` and `results/`) remain under the Open Data Commons
Open Database License v1.0 (https://doi.org/10.13026/c2294b). Files derived from VitalDB are under CC BY 4.0, with
attribution to VitalDB (https://doi.org/10.13026/czw8-9p62). The pilot results derived from the MIMIC Database
(https://doi.org/10.13026/C2JS34) remain under the Open Data Commons Attribution License v1.0.
`data/dev_alert_times.csv.gz` comes from the authors' own simulated development stream and contains no patient data.
