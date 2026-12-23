# Design note: the forest on attacks it never saw (exploratory)

Date: 2026-12-23. Written and committed before any run of this analysis. Nothing here is scored on Zones C, D or V-C.

## Question
The supervised forest detects Steady on VitalDB (29/30 ward, 30/30 bed) when Steady is in its training set. Steady
waits 5 to 10 minutes between alerts, so the forest may only have learned this script. Does its detection of an attack
survive when that attack is left out of training?

## Data
- MIMIC-III: fit on Zone A, threshold on held-out Zone A, test on Zone B. VitalDB: the same with V-A and V-B.
- Both levels: ward hours and bed-hours, as in the studies.
- Training hours: the existing supervised training injections into the fitting zone (`*/supervised/injected_{ward,bed}`,
  seeds 2030 ward and 2031 bed, six attacks × 3 copies). They were made for the supervised reference and are reused
  unchanged.
- Test hours: new injections into the calibration zone, one copy of 30 episodes per attack, with the frozen mechanisms
  and placement rules (ward placement as Zone C, bed placement bed-first as Zone D), payload pool and Mimic segments
  from the fitting zone, Poisson at 6.77/h (MIMIC) and at the V-A per-bed mean (VitalDB). Seeds: MIMIC ward 2034,
  MIMIC bed 2035, VitalDB ward 2036, VitalDB bed 2037.

## Procedure
1. Split the fitting zone at the hour index used by the detectors (85% of complete ward hours; the bed level uses the
   same hour index). Hours before the cut train; clean hours from the cut on are the held-out threshold set.
2. For each trained attack t (six): a random forest (500 trees, balanced classes, random_state 0, same selected
   features as the label-free scorers of that study) on clean training hours (label 0) and the attacked hours of t's
   three training copies before the cut (label 1; at the bed level only the attacked bed's hours).
3. Threshold: conformal p-value against the held-out clean fitting hours; alarm at p ≤ 0.05 (ward) or p ≤ 0.0125 (bed).
4. Test on the calibration zone: false alarms on its clean hours (count, rate, one-sided exact binomial test of
   rate ≤ α); for each tested attack, episodes detected of 30 (ward: an alarm on an hour overlapping the episode; bed:
   on the attacked bed's overlapping bed-hours), with the chance level Σ_e 1 − (1 − FPR)^{n_e} from the clean rate.
5. Report a 6×6 table per source and level: trained attack (rows) by tested attack (columns), with chance levels and
   the false-alarm count of each trained model.

## Reading, fixed now (from the editor's rules)
| Result | What the paper may say |
|---|---|
| Forest trained on Mimic is near chance on Mimic | Consistent with the limit statement |
| Forest trained on Mimic clearly beats chance | Mimic is not a perfect copy; say so and do not use it as support for a limit |
| Steady detection collapses when Steady is left out of training | The forest learns the attack script, so labels help only for known attacks |
| Steady detection survives | The signal is general, and label-free scorers waste it |

"Survives" means the Steady column, outside the Steady row, is clearly above its chance level in that source and level;
it is judged by the one-sided binomial test against the chance level (approximate, Holm over the 30 off-diagonal cells
of each table). The whole analysis is exploratory and is labelled so wherever its numbers appear.
