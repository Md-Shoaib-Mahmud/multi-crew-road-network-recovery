# Full Reproduction Mode on a cluster

`slurm_reproduce.sbatch` is a generic template; add your cluster's partition/account/memory options. The stage groups
are submitted in order, each after the previous one has finished (`--dependency=afterok:<jobid>`):

```bash
mkdir -p outputs
sbatch --export=ALL,STAGE_GROUP=inputs      hpc/slurm_reproduce.sbatch                 # data, rebuild, tests, surrogates, plan
sbatch --export=ALL,STAGE_GROUP=references  --array=0-3  hpc/slurm_reproduce.sbatch    # certified optima (~18 core-h)
sbatch --export=ALL,STAGE_GROUP=experiments --array=0-19 hpc/slurm_reproduce.sbatch    # E1-E3, E5, R0-R3 (~830 core-h)
sbatch --export=ALL,STAGE_GROUP=timed --exclusive --array=0-3 hpc/slurm_reproduce.sbatch   # E4, R5 (~745 core-h)
sbatch --export=ALL,STAGE_GROUP=analysis    hpc/slurm_reproduce.sbatch                 # merge, analysis, comparison
```

Every array task computes the same deterministic assignment of run groups (longest-processing-time first on the run
costs in `data_v2/cost_model/`), so the tasks never run the same group; a resubmitted task skips every run that is
already logged. The timed experiments (equal wall-clock comparisons) start from empty equilibrium caches and should run
on otherwise idle (exclusive) nodes, as in the study. Before submitting the real profiles, test the chain with
`python scripts/reproduce_all.py --smoke --jobs 4` (about 10 min with 4 processes; it skips the test suite, the
regression check and the comparison, which need all networks or the full design; run the test suite separately as
described in the main README, section Verification).

Outputs: `outputs/full_reproduction/` (results, tables, figures, logs); the comparison with the archived results and the
manuscript is written to `outputs/full_reproduction/logs/full_reproduction/`.
