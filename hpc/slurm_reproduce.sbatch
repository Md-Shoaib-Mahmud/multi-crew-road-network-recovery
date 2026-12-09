#!/bin/bash
# Generic SLURM template for Full Reproduction Mode (one stage group per submission; see hpc/README.md).
# Fill in the scheduler options of your cluster; nothing here is specific to the cluster the study used.
#SBATCH --job-name=ise571-reproduce
#SBATCH --cpus-per-task=28
#SBATCH --time=48:00:00
#SBATCH --output=outputs/slurm-%x-%A_%a.out
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --mem=<memory>
##SBATCH --exclusive                 # for the timed experiments (STAGE_GROUP=timed)
##SBATCH --array=0-19                # experiments: 20 tasks (main), 4 tasks (timed); references: 4 tasks
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# activate the environment created from requirements.txt or environment.yml, e.g.
#   source .venv/bin/activate      or      conda activate ise571
TI="${SLURM_ARRAY_TASK_ID:-0}"
TC="${SLURM_ARRAY_TASK_COUNT:-1}"
J="${SLURM_CPUS_PER_TASK:-1}"
case "${STAGE_GROUP:?set STAGE_GROUP=inputs|references|experiments|timed|analysis}" in
  inputs)      python scripts/reproduce_all.py --stages data,rebuild_data,tests,surrogates,plan --jobs "$J" ;;
  references)  python scripts/reproduce_all.py --stages references --task-index "$TI" --task-count "$TC" --jobs "$J" ;;
  experiments) python scripts/reproduce_all.py --stages experiments --task-index "$TI" --task-count "$TC" --jobs "$J" \
                 --exclude-experiments E4_wallclock R5_wallclock_exclusive ;;
  timed)       python scripts/reproduce_all.py --stages experiments --task-index "$TI" --task-count "$TC" --jobs "$J" \
                 --experiments E4_wallclock R5_wallclock_exclusive ;;
  analysis)    python scripts/reproduce_all.py --stages progress,regression,lambda,analysis,publication,compare --jobs "$J" ;;
  *) echo "unknown STAGE_GROUP" >&2; exit 2 ;;
esac
