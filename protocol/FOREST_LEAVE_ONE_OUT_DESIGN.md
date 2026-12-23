# Design note: the forest trained on five attacks, tested on the sixth (exploratory)

Date: 2026-12-23. Written and committed before any run of this analysis. Nothing is scored on Zones C, D or V-C.

## Question
The 6×6 tables (`PHASE1B_DESIGN.md`) train on one attack at a time. Does training on the other five attacks together
let the forest detect the sixth, in particular Steady?

## Procedure
Identical to `PHASE1B_DESIGN.md` (same zones, cut, held-out threshold set, test copies, seeds, forest, α, chance level,
false-alarm test), except step 2: for each left-out attack t, the positive training hours are the attacked hours of all
five other attacks (three training copies each, before the cut). The model is tested on the calibration zone for all
six attacks; the cell of interest is the left-out attack t. Both sources (MIMIC-III A → B, VitalDB V-A → V-B), both
levels. Above chance: one-sided binomial test of the left-out cell against its chance level, Holm over the six
left-out cells of each source and level.

## Reading, fixed now
- Steady (left out) at chance: "labels help only for attacks in the training set".
- Steady (left out) above chance: "training on several attacks transfers in part", with the numbers.
A row whose false-alarm test rejects on the calibration zone is reported but is not a clean comparison.
