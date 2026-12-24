# Development-stream alert times (Replay and Flood timing)

Published with the code.

`dev_alert_times.csv.gz` holds two columns, `attack` and `timestamp`, one row per emergency message of the two
simulated development files that the testbed injectors draw from:

- `A5-R` (Replay): the emergency rows of `baseline_data/interleaved/attack5_interleaved.csv`;
- `A2` (Flood): the emergency rows of `baseline_data/interleaved/attack2_interleaved.csv`.

Rows keep the order of the source files, which the injectors index into. Row counts, time spans and the file hash are
in `dev_alert_times.json`.

The files come from the simulated retirement-home MQTT stream used to develop the original detector. They contain no
patient data and no recording of a real person; the timestamps are simulated. Topics, heart-rate values and message
texts are left out because the testbed injectors do not use them: `bridgeguard/inject_testbed.episode_timing`
keeps only each alert's offset from the start of its two-hour segment, and forged payloads come from Zone A.

The authors' export script wrote the file and checked, for both attacks and 20 random draws, that episode timing drawn
from the timestamps alone is identical to timing drawn from the full files (`timing_identical_on_20_draws`).

`bridgeguard/dev_timing.py` reads this file whenever the two development CSVs are absent, with the other event columns
left empty. `tests/test_dev_timing.py` checks the file against its recorded hash and row counts.
