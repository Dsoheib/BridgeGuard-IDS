# Lock box

The files in this folder are kept exactly as they were recorded, so their contents, including the hashes they record,
are not edited after the fact.

## Paths written by the authors' private repository

Some records and comments name files by their path in the authors' private development repository:

| Written as | Means, in this repository |
|---|---|
| `revision/...` (for example `revision/VITALDB_PROTOCOL.md`, `revision/TESTBED_SCORERS.md`) | `protocol/...` |
| `configs/v2.yaml` | `configs/protocol.yaml` |

## Which injector code each injection record refers to

**Ward study (Zone C): `testbed_injections.json`**

- **Recorded hashes:** `inject_testbed.py` SHA-256 `eb7721e3…` and `inject.py` SHA-256 `6b6cf9a6…`.
- **Where that version is:** the earlier version of `bridgeguard/inject_testbed.py` exists only in the private history,
  where it was committed on 16 November 2026, before Zone C was injected.
- **What changed since:** the current file (SHA-256 `1f52f4a9…`) differs from that version in one way only. It adds
  two functions for the bed-level study, `place_bed_first` and `build_bed_first`. Every line of the earlier version,
  including `build()`, which places the ward episodes, is unchanged. `inject.py` is the same file (`6b6cf9a6…`).
- **Reproduction check, run on 24 December 2026:** the current code of this repository was run in a clean copy, with
  `testbed/run_testbed.py`, stage `inject`, configuration `configs/protocol.yaml`. The Replay and Flood timing came
  from the published alert times in `data/dev_alert_times.csv.gz`, not from the full development stream. The check
  regenerated all 18 ward injection files and `episodes.json`. All 18 file hashes and the episode-list hash are
  identical to those in `testbed_injections.json`.

**Bed study (Zone D): `testbed_injections_D.json`**

It records `inject_testbed.py` SHA-256 `1f52f4a9…`, which is the current file.

**VitalDB studies (V-C): `vitaldb_injections_ward.json` and `vitaldb_injections_bed.json`**

- **What the records hold:** no file hash of the injector. The private-repository versions of these two records name
  private commit `fac152b` (23 December 2026, "VitalDB design frozen on V-A/V-B"). That field was removed when the
  records were copied here.
- **Code at that commit:** `inject_testbed.py` has SHA-256 `1f52f4a9…` and `inject.py` has `6b6cf9a6…`. Both are
  identical to the current files.
- **Not checked:** the VitalDB injection files were not regenerated for this note.
