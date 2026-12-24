# Design note: Steady at six rates (exploratory)

Date: 2026-12-24. Written and committed before any run of this analysis. Requested by the authors. Nothing here reads
or scores Zones C, D or V-C.

## Question
Each attack was run at one rate. Steady adds about 8 alerts per hour. At what rate does label-free detection begin?

## Attack
Steady at r = 2, 4, 8, 16, 32 and 64 alerts per hour. The mechanism is the frozen Steady script
(`bridgeguard/inject.a5_script`) with its waits scaled by 8/r. An episode has round(2.375 r) waits drawn uniformly
from the integers in [round(2400/r), round(4800/r)] seconds, plus one alert. At r = 8 this is exactly the frozen Steady
attack: 19 waits of 300–600 s, 20 alerts. The episode span stays about 2.4 h at every rate, so chance levels are
comparable across rates. Payloads, placement and mode (added alerts) are the frozen Steady rules. Ward placement is as
Zone C; bed placement is bed-first, as Zone D. One copy of 30 episodes per rate.

## Data
- MIMIC-III: inject into Zone B, with the payload pool from Zone A. VitalDB: inject into V-B, with the pool from V-A.
- Both levels.
- Injection seeds: MIMIC ward 2040, MIMIC bed 2041, VitalDB ward 2042, VitalDB bed 2043.

## Scoring
- The ten label-free scorers, with their frozen features and hyperparameters, seed 0 only.
- Each is fitted on Zone A (V-A) as in the studies, with BridgeGuard's saved seed-0 model.
- Each is calibrated on the clean hours of Zone B (V-B), as in the studies. Alarms are at p ≤ 0.05 for the ward and
  p ≤ 0.0125 per bed.
- The attacked copies are copies of the calibration zone itself. The clean false-alarm rate on B is therefore
  in-sample: about α by construction, and it is not a test of calibration. Each attacked hour's clean counterpart is one
  of about 500 calibration hours, so the threshold barely changes.
- The chance level of each cell is computed as in the studies, from the scorer's clean false-alarm rate on B.

## Output and reading rule
For each source, level, rate and scorer, the output gives episodes detected of 30 and the chance level, written to
`results/audit/steady_sweep.json` by `audit/steady_sweep.py`. The paper reports the best label-free count per
rate, with its chance level, in one small figure. The figure carries the criterion line at 24 and is marked
exploratory and calibration-zone. The reading rule, fixed now: the "onset" is the lowest rate at which the best scorer
reaches 24 of 30. If none does at 64 per hour, the paper says so. The result is reported whatever it shows. It does not
change any test-zone result or the criterion verdict.
