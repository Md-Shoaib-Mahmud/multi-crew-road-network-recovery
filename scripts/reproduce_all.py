"""Full Reproduction Mode: re-run the complete study from the public data with the study's settings.

    python scripts/reproduce_all.py --stages all --jobs 28                     # everything, one (large) machine
    python scripts/reproduce_all.py --smoke --jobs 4                           # orchestration test, about 10 min

    # on a cluster (see hpc/README.md): inputs once, then the experiments as a job array, then the analysis
    python scripts/reproduce_all.py --stages data,rebuild_data,tests,references,surrogates,plan --jobs 28
    python scripts/reproduce_all.py --stages experiments --task-index $I --task-count 20 --jobs 28 \
        --exclude-experiments E4_wallclock R5_wallclock_exclusive
    python scripts/reproduce_all.py --stages experiments --task-index $I --task-count 4 --jobs 28 \
        --experiments E4_wallclock R5_wallclock_exclusive                      # timed experiments: exclusive nodes
    python scripts/reproduce_all.py --stages regression,lambda,analysis,publication,compare --jobs 28

Compute (measured in the HPC study, docs/REPRODUCIBILITY.md): 1,572 core-hours for the 23,314 runs (longest single
run 2.7 h), about 18 core-hours for the certified Anaheim optima, under 1 core-hour for the Sioux Falls optima and
roughly 2 core-hours of GNN training per network if --retrain is used. Every run is single-threaded; parallelism is
across worker processes (--jobs).

What this script does NOT do differently from the study: every stage calls the unchanged research scripts in
scripts/ with the arguments of the HPC campaign (Main_Research_HPC*.ipynb of the two campaign packages). It only
arranges the folders so that a single repository replaces the two campaign packages:
  * all outputs go to --out (default outputs/full_reproduction); nothing shipped is modified;
  * the data root is a fresh folder <out>/data that holds only the verified raw TNTP files, so the processed data
    (networks, solver validation, damage scenarios, surrogate datasets) and the Sioux Falls state tables are
    recomputed, not copied; they are then compared with the SHA-256 values recorded in the study
    (docs/v1/MANIFEST_v1_inputs.sha256.csv) and with the shipped copies;
  * the first campaign (profile "full", experiments E1-E5) and the revision (profile "revision", R0-R5) write to the
    same run folder; the analysis selects each campaign's runs through its own plan file, exactly as in the study;
  * the trained surrogates are the shipped models (PRECOMPUTED-INPUT) unless --retrain is given.
Stages: data, rebuild_data, tests, references, surrogates, plan, experiments, progress, regression, lambda, analysis,
publication, compare.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["data", "rebuild_data", "tests", "references", "surrogates", "plan", "experiments", "progress", "regression",
          "lambda", "analysis", "publication", "compare"]
NETS = ["SiouxFalls", "Anaheim", "ChicagoSketch"]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        self.data = self.out / "data"
        self.logs = self.out / "logs" / "full_reproduction"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ)
        self.env.update({
            "UE_RECOVERY_ROOT": str(ROOT), "UE_OUTPUT_DIR": str(self.out), "UE_PREVIOUS_OUTPUTS": str(self.out),
            "UE_DATA_ROOT": str(self.data), "UE_PROCESSED_DIR": str(self.data / "processed"),
            "UE_MODELS_DIR": str(self.out / "models_retrained" if a.retrain != "none" else ROOT / "models"),
            "NUMBA_CACHE_DIR": str(self.out / ".numba_cache"), "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")})
        for k in THREAD_VARS:
            self.env.setdefault(k, "1")
        self.jobs = a.jobs or usable_cpus()

    def say(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.logs / "reproduce_all.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def run(self, name, cmd, ok=(0,), env=None):
        log = self.logs / f"{name}.log"
        self.say(f"$ {' '.join(map(str, cmd))}  (log: {log.name})")
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as fh:
            p = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env or self.env, stdout=fh,
                               stderr=subprocess.STDOUT)
        if p.returncode not in ok:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            raise SystemExit(f"{name} failed (exit code {p.returncode}); last lines of {log}:\n" + "\n".join(tail))
        self.say(f"{name}: done in {time.time() - t0:,.0f} s")
        return p.returncode

    def py(self, name, script, *args, ok=(0,)):
        return self.run(name, [sys.executable, "-u", ROOT / "scripts" / script, *args], ok=ok)

    # ---------------------------------------------------------------------------------------------- stages
    def stage_data(self):
        """Download (pinned commit) and verify the raw TNTP files, then copy them into the fresh data root."""
        sys.path.insert(0, str(ROOT / "src"))
        from ise571_repro import data_access as D
        nets = ["SiouxFalls"] if self.a.smoke else D.ALL_NETWORKS
        recs = D.fetch(nets, raw_dir=ROOT / "data" / "raw" / "TransportationNetworks", log=self.say)
        dst = self.data / "raw" / "TransportationNetworks"
        for r in recs:
            (dst / r["file"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "data" / "raw" / "TransportationNetworks" / r["file"], dst / r["file"])
        self.say(f"data: {len(recs)} raw files verified (SHA-256 of the study) and copied to {dst}")

    def stage_rebuild_data(self):
        """prepare_data.py with the campaign's steps (v1 notebook, stage rebuild_data), then a comparison of every
        regenerated file with the SHA-256 recorded in the study and with the shipped scenario files."""
        steps = ["scenarios", "surrogate_data"] if self.a.smoke else ["manifest", "tables", "validate", "scenarios",
                                                                      "surrogate_data"]
        nets = ["SiouxFalls"] if self.a.smoke else NETS
        self.py("rebuild_data", "prepare_data.py", "--steps", *steps, "--networks", *nets, "--jobs", self.jobs,
                "--force")
        import csv
        man = {r["path"]: r["sha256"] for r in csv.DictReader(open(ROOT / "docs" / "v1" / "MANIFEST_v1_inputs.sha256.csv",
                                                                     encoding="utf-8"))}
        rows = []
        proc = self.data / "processed"
        for p in sorted(proc.rglob("*")):
            if not p.is_file():
                continue
            rel = "data/processed/" + p.relative_to(proc).as_posix()
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            shipped = ROOT / rel
            rows.append(dict(file=rel, sha256=h, recorded_in_study=man.get(rel, ""),
                             identical_to_study=(h == man[rel]) if rel in man else None,
                             identical_to_shipped=(h == hashlib.sha256(shipped.read_bytes()).hexdigest())
                             if shipped.exists() else None))
        self._write_csv("rebuild_data_comparison.csv", rows)
        same = sum(r["identical_to_study"] is True for r in rows)
        known = sum(r["identical_to_study"] is not None for r in rows)
        self.say(f"rebuild_data: {same} of {known} regenerated files with a recorded hash are byte-identical to the "
                 "study's files (see rebuild_data_comparison.csv). The CSV tables of the surrogate datasets cannot be: "
                 "they hold measured solve times, and the study's copies store Delta with the penalty factor of their "
                 "generation (5x, later raised to 50x; train_surrogates.py recomputes Delta). The .npz files beside "
                 "them hold the training features and labels; on other hardware their equilibrium labels can differ "
                 "in the last digits.")

    def stage_tests(self):
        """The research test suite. Full run: on the fresh data root (all five networks, regenerated processed data).
        Smoke run (only with --stages tests): on the repository's own data, because the smoke data root holds Sioux
        Falls only; the suite then needs the files of `python scripts/download_data.py --all`."""
        env = None
        if self.a.smoke:
            env = {k: v for k, v in self.env.items() if k not in ("UE_DATA_ROOT", "UE_PROCESSED_DIR")}
        self.run("tests", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], env=env)

    def stage_references(self):
        """Certified optima: Sioux Falls (all 2^n states, n <= 14) and Anaheim n = 20, K = 1 (heavy)."""
        if self.a.smoke:
            first = [s for s in self._test_scenarios("SiouxFalls") if len(s["segments"]) == 10][0]
            self.py("references_sf", "exact_reference.py", "--network", "SiouxFalls", "--max-n", 10, "--crews", 1, 2,
                    "--scenarios", first["scenario_id"], "--jobs", self.jobs)
        else:
            ti, tc = self.a.task_index or 0, self.a.task_count or 1
            if tc > 1:      # array tasks write their own certificate shard; merged before the analysis (as in the study)
                self.env["UE_CERTIFICATE_SHARD"] = f"task{ti}.csv"
            if ti == 0:     # Sioux Falls (all 2^n states, about 0.6 core-hours) in one task only: no concurrent writers
                self.py("references_sf", "exact_reference.py", "--network", "SiouxFalls", "--max-n", 14, "--jobs",
                        self.jobs)
            an20 = [s["scenario_id"] for s in self._test_scenarios("Anaheim") if len(s["segments"]) == 20]
            mine = an20[ti::tc]
            if mine:
                self.py(f"references_anaheim_task{ti}", "exact_reference.py", "--network", "Anaheim", "--max-n", 20,
                        "--crews", 1, "--jobs", self.jobs, "--scenarios", *mine)
            self.env.pop("UE_CERTIFICATE_SHARD", None)
            if tc > 1:
                return
        self._merge_certificates()

    def _merge_certificates(self):
        """reference_export.py: merge the certificate shards of array tasks into results/reference/certified_optima.csv
        (no-op when the references ran in one task), then compare the certified optima with the archived ones."""
        self.env.pop("UE_CERTIFICATE_SHARD", None)
        self.py("reference_export", "reference_export.py")
        self._compare_references()

    def _compare_references(self):
        import pandas as pd
        new_p = self.out / "results" / "reference" / "certified_optima.csv"
        if not new_p.exists():
            return
        new = pd.read_csv(new_p, float_precision="round_trip")
        old = pd.read_csv(ROOT / "hpc_results" / "results" / "reference" / "certified_optima.csv",
                          float_precision="round_trip")
        m = new.merge(old, on=["network", "scenario_id", "K"], suffixes=("", "_hpc"))
        m["rel_diff"] = (m["optimum"] - m["optimum_hpc"]).abs() / m["optimum_hpc"].abs()
        m["same_solution"] = m["solution"] == m["solution_hpc"]
        m[["network", "scenario_id", "K", "optimum", "optimum_hpc", "rel_diff", "same_solution"]].to_csv(
            self.logs / "references_vs_hpc.csv", index=False)
        self.say(f"references: {len(m)} certified optima in common with the study, max relative difference "
                 f"{m['rel_diff'].max():.2e}, identical solutions {int(m['same_solution'].sum())}/{len(m)}")

    def stage_surrogates(self):
        """Shipped models (default): accuracy evaluation and schedule ranking only (v1 notebook, stage surrogates).
        --retrain weights|full: retrain (full also re-runs the architecture selection)."""
        nets = ["SiouxFalls"] if self.a.smoke else NETS
        dev = self.a.device
        if self.a.retrain != "none":
            mdir = Path(self.env["UE_MODELS_DIR"])
            mdir.mkdir(parents=True, exist_ok=True)
            if self.a.retrain == "full":
                self.py("gnn_cost", "gnn_cost.py")
                self.py("select_gnn", "select_gnn.py", "--networks", *nets, "--device", dev)
            else:
                for f in (ROOT / "models").glob("*_gnn_config.json"):
                    shutil.copy2(f, mdir / f.name)
            self.py("train_surrogates", "train_surrogates.py", "--networks", *nets, "--device", dev,
                    *(["--ensemble", 3, "--epochs", 30] if self.a.smoke else []))
        else:
            sur = self.out / "results" / "surrogate"
            sur.mkdir(parents=True, exist_ok=True)
            for f in (ROOT / "models" / "training_records").glob("*"):
                shutil.copy2(f, sur / f.name)
            self.py("surrogate_eval", "train_surrogates.py", "--networks", *nets, "--eval-only", "--device", "cpu")
        self.py("schedule_ranking", "surrogate_schedule_ranking.py", "--network", "SiouxFalls",
                *(["--n-schedules", 100, "--crews", 2] if self.a.smoke else []))

    def _profiles(self):
        return ["smoke", "revision_smoke"] if self.a.smoke else ["full", "revision"]

    def stage_plan(self):
        for prof in self._profiles():
            self.py(f"plan_{prof}", "run_experiments.py", "--profile", prof, "--dry-run", "--jobs", self.jobs,
                    "--task-count", self.a.task_count or 1)

    def stage_experiments(self):
        for prof in self._profiles():
            args = ["--profile", prof, "--jobs", self.jobs, "--task-index", self.a.task_index or 0,
                    "--task-count", self.a.task_count or 1]
            if self.a.experiments:
                args += ["--experiments", *self.a.experiments]
            if self.a.exclude_experiments:
                args += ["--exclude-experiments", *self.a.exclude_experiments]
            # exit code 3 = some runs failed and were logged (as in the campaign: inspected, then resumed)
            self.py(f"experiments_{prof}_task{self.a.task_index or 0}", "run_experiments.py", *args, ok=(0, 3))

    def stage_progress(self):
        for prof in self._profiles():
            self.py(f"progress_{prof}", "progress.py", "--profile", prof)

    def stage_regression(self):
        self._merge_certificates()
        runs = self.out / "results" / "runs"
        if not any((runs / "E1_main").rglob("*.jsonl")):
            # the R0 anchors are re-runs of first-campaign E1_main runs; without those there is nothing to compare
            self.say("regression: skipped, no first-campaign E1_main runs in this output (a smoke run has none)")
            return
        self.py("regression", "regression_check.py", "--v1-runs", runs, "--v2-runs", runs, ok=(0, 4))

    def stage_lambda(self):
        self.py("lambda_states", "lambda_analysis.py", "--part", "states")

    def stage_analysis(self):
        runs = self.out / "results" / "runs"
        v2_plan = "revision_smoke" if self.a.smoke else "revision"
        self.py("analyze", "analyze.py", "--v1-runs", runs, "--v2-runs", runs, "--v2-plan", v2_plan)
        self.py("lambda_runs", "lambda_analysis.py", "--part", "runs")
        self.py("evaluate_results", "evaluate_results.py")
        self.py("environment_analysis", "write_environment.py", "--out",
                self.out / "logs" / "environment" / "environment_analysis.json")

    def stage_publication(self):
        self.py("publication", "make_publication_outputs.py")

    def stage_compare(self):
        """Regenerate the manuscript's values from the REPRODUCED outputs and compare them with the manuscript and
        with the archived HPC values. Exit code 2 (some values differ) is a result, not a failure."""
        if self.a.smoke:
            self.say("compare: skipped, the tiny smoke profiles reproduce none of the manuscript's values")
            return
        self.py("compare", "verify_manuscript_numbers.py", "--source", self.out, "--out",
                self.logs / "manuscript_values_reproduced.csv", ok=(0, 2))

    # ---------------------------------------------------------------------------------------------- helpers
    def _test_scenarios(self, net):
        return json.loads((self.data / "processed" / "scenarios" / f"{net}_test.json").read_text(encoding="utf-8"))

    def _write_csv(self, name, rows):
        import csv
        if not rows:
            return
        with open(self.logs / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help="comma-separated subset of: " + ",".join(STAGES))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "full_reproduction"))
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0 = all usable CPUs)")
    ap.add_argument("--task-index", type=int, default=None, help="array task index (experiments, Anaheim references)")
    ap.add_argument("--task-count", type=int, default=None)
    ap.add_argument("--experiments", nargs="*", default=None)
    ap.add_argument("--exclude-experiments", nargs="*", default=None)
    ap.add_argument("--retrain", choices=["none", "weights", "full"], default="none")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true", help="tiny profiles (smoke, revision_smoke) on Sioux Falls only: "
                                                         "tests the orchestration, reproduces nothing; the stages "
                                                         "tests, regression and compare are skipped (see the log)")
    a = ap.parse_args()
    if a.smoke and a.out == str(ROOT / "outputs" / "full_reproduction"):
        a.out = str(ROOT / "outputs" / "smoke_reproduction")
    stages = STAGES if a.stages == "all" else [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stages {bad}; choose from {STAGES}")
    r = Runner(a)
    if a.smoke and a.stages == "all":
        stages = [s for s in stages if s != "tests"]
        r.say("smoke run: stage 'tests' is left out (the smoke data root holds Sioux Falls only). Run the test suite "
              "with `python scripts/download_data.py --all` and `python -m pytest -q -p no:cacheprovider`.")
    r.say(f"Full Reproduction Mode{' (SMOKE: orchestration test only)' if a.smoke else ''}: stages {stages}, "
          f"{r.jobs} worker processes, outputs {r.out}")
    status = []
    for s in STAGES:
        if s in stages:
            t0 = time.time()
            r.say(f"=== stage {s}")
            getattr(r, f"stage_{s}")()
            status.append(dict(stage=s, seconds=round(time.time() - t0, 1)))
    (r.logs / f"stages_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(status, indent=1))
    r.say("finished: " + ", ".join(f"{x['stage']} {x['seconds']:.0f} s" for x in status))


if __name__ == "__main__":
    main()
