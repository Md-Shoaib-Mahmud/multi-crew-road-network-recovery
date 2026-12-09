# Verification run of the notebook (Demonstration Mode)

The outputs shown in `multi-crew-road-network-recovery.ipynb` come from this run. On 6 December 2026 the repository ZIP was
extracted into an empty folder and the 18 public data files were downloaded from the pinned commit. The notebook was
then executed from top to bottom in a Jupyter kernel (nbclient), with no errors. After the run, the wording of one
text (markdown) cell was edited (Section 11, the sentence on the MIP baseline). The release notebook was later
renamed and its Colab bootstrap was updated with the public repository URL. The saved outputs remain those of this
local Jupyter run.

| item | value |
|---|---|
| mode | demo (results read from: HPC-ARCHIVED) |
| machine | Windows AMD64, 12 logical CPUs, CPU only; Python 3.12.0 |
| packages that differ from `requirements.txt` | numpy 2.2.4 (pinned 2.2.6), scipy 1.16.1 (pinned 1.16.3), matplotlib 3.10.3 (pinned 3.10.9) |
| notebook wall-clock time | 9.5 min |
| raw TNTP files verified (SHA-256 of the study) | 18 |
| test scenarios regenerated identically | 20 |
| re-executed runs that reproduced their archived record | 17 of 17 (largest relative difference of the objective 4.9e-09) |
| manuscript values regenerated at the printed precision | 318 MATCH, 0 other, of 318 |
| research test suite (`pytest`) | 48 tests: 47 passed; `test_braess_analytic` stopped with FileNotFoundError because the Braess network (`python scripts/download_data.py --all`) had not been downloaded on this machine, so that test was not run to completion |

Files: `notebook_run_record.json` (written by the notebook's last cell), `demo_runs.csv` (each re-executed run next to
its archived record; columns `*_demo` and `*_hpc`) and `manuscript_values_hpc-archived.csv` (each printed value, its
regenerated value and the agreement). Run times (`wall_s_demo`) are measurements of this machine. Running the notebook
again overwrites the outputs under `outputs/`, not these records.
