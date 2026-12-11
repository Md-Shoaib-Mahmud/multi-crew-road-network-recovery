# Verification run of the notebook (Demonstration Mode)

The outputs saved in `multi-crew-road-network-recovery.ipynb` come from this run. On 11 December 2026, after the
notebook and the README had been revised for readability (layout of the notebook, one output per table, number
formats, check verdicts, figures, the look of tables in Google Colab), the notebook was executed from top to bottom in
a Jupyter kernel (nbclient, with the machine's local Jupyter installation, not Google Colab) in a fresh copy of the
repository, without downloaded data and without `outputs/`; the notebook downloaded the 18 public data files from the
pinned commit itself. The run ended with no errors and no output on stderr. The notebook of the repository is the
executed notebook as nbclient wrote it. After the run, only this folder, `docs/REPRODUCIBILITY.md`, the README figures
in `docs/images/` (copied from the run's figures) and `MANIFEST.sha256.csv` changed; no file that the notebook reads
or imports changed.

| item | value |
|---|---|
| mode | demo (results read from: HPC-ARCHIVED) |
| machine | Windows AMD64, 12 logical CPUs, CPU only; Python 3.12.0 |
| packages that differ from `requirements.txt` | matplotlib 3.10.3 (pinned 3.10.9), numpy 2.2.4 (pinned 2.2.6), scipy 1.16.1 (pinned 1.16.3) |
| notebook wall-clock time | 11.0 min, including the download of the data |
| raw TNTP files verified (SHA-256 of the study) | 18 |
| test scenarios regenerated identically | 20 |
| archived runs compared run by run with the runs planned by the code | 23,314 of 23,314 planned runs archived exactly once; none missing, none unplanned, none duplicated |
| re-executed runs that reproduced their archived record | 17 of 17 (same schedule, number of exact solves and generations; largest relative difference of the objective 4.9e-09) |
| manuscript values regenerated at the printed precision | 345 of 345 MATCH (0 other) |
| figures saved (`outputs/figures/`, PDF and PNG) | 21 |
| `python scripts/verify_manuscript_numbers.py` (run separately, in the same copy after the run) | 345 of 345 values MATCH |
| test suite (`pytest`, run separately in the same copy) | 56 of the 57 tests passed; the 57th, `test_braess_analytic`, reads the Braess network, which was not downloaded on this machine (`download_data.py` without `--all`), and stopped with `FileNotFoundError`, so it is not verified |

Files: `notebook_run_record.json` (written in Section 11 of the notebook), `demo_runs.csv` (each re-executed run
next to its archived record; columns `*_demo` and `*_hpc`) and `manuscript_values_hpc-archived.csv` (each printed
value, its regenerated value and the agreement, as Section 8.10 of the notebook writes it), copied from `outputs/` of
the run with line endings converted to LF; run times (`wall_s_demo`) are measurements of this machine. The value
comparison is the same, byte for byte, as that of the run of 10 December. `verify_manuscript_numbers.py` writes its
own comparison to the same file name (with an added column `source`); it was run after these files had been copied.
Running the notebook again overwrites the outputs under `outputs/`, not these records.

## Run in Google Colab

On 11 December 2026 this version of the notebook (commit `65792e8`) was run in Google Colab, opened through the
link in the README in a new runtime (Python 3.13.18, Linux x86_64, 2 logical CPUs), with Runtime > Run all. As
described in the README, the setup cell cloned the repository, installed `requirements.txt` and stopped once because
the pinned numpy and matplotlib replaced versions that the session had already imported; Runtime > Restart session
and run all then ran every cell without an error. Its run record (Table 11.1 of the notebook):

| item | value |
|---|---|
| overall | every check of the session passed |
| raw TNTP files verified | 18 |
| test scenarios regenerated identically | 20 |
| re-executed runs that reproduced their archived record | 17 of 17 (largest relative difference of the objective 9.4e-15) |
| manuscript values regenerated at the printed precision | 345 of 345 MATCH |
| figures saved | 21 |
| repository revision | `65792e8` |
| running time from the setup cell after the restart | 8.4 min |

The files of that run were not kept; the records in this folder and the outputs saved in the notebook are those of the
local run above. Earlier Colab runs gave the same results: on 10 December 2026 with the version before the revision
for readability, and on 11 December 2026 with commits `2a0507e` and `41fb7e7`.
