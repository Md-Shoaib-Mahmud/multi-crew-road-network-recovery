"""Runtime support for Main_Research_HPC_v2.ipynb: settings, logging, stage control, logged command execution with
progress lines, monitoring and packaging of the outputs.

The notebook is the single entry point; every research step is a script under scripts/ (also runnable on its own).
This module only orchestrates: it never changes what a script computes.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

# v2 stages (Main_Research_HPC_v2.ipynb). "references" solves the Anaheim n = 20 state tables (heavy; own job array).
STAGE_ORDER = ["setup", "verify", "tests", "consolidate", "references", "plan", "experiments", "progress",
               "regression", "lambda", "analysis", "comparison", "publication", "package"]


def _env(name, default):
    v = os.environ.get(name)
    return default if v in (None, "") else v


def _env_bool(name, default):
    v = os.environ.get(name)
    if v in (None, ""):
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def in_batch_job() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID"))


def usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return os.cpu_count() or 1


@dataclass
class Settings:
    profile: str = "revision_smoke"
    stages: list = field(default_factory=lambda: list(STAGE_ORDER))
    n_jobs: int = 0                       # 0 = SLURM_CPUS_PER_TASK or all usable CPUs
    task_index: int | None = None         # None = SLURM_ARRAY_TASK_ID or 0
    task_count: int | None = None         # None = SLURM_ARRAY_TASK_COUNT or 1
    experiments: list = field(default_factory=list)          # only these experiments (empty = all)
    exclude_experiments: list = field(default_factory=list)  # skip these (e.g. E4_wallclock in the main array)
    networks: list = field(default_factory=list)             # empty = all three networks
    recompute_references: bool = False
    retrain_surrogates: str = "none"      # none | weights | full
    rebuild_data: bool = False
    run_tests: bool = True
    allow_heavy_on_login_node: bool = False
    display_figures: bool = True
    package_raw_runs: bool = False
    device: str = "auto"
    tag: str = ""
    reuse_v1_cache: bool = True           # v2: read the consolidated v1 oracle cache (saves computer time only)

    def resolved_jobs(self) -> int:
        if self.n_jobs:
            return int(self.n_jobs)
        v = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("PBS_NCPUS") or os.environ.get("NCPUS")
        return int(v) if v else usable_cpus()

    def resolved_task(self) -> tuple:
        ti = self.task_index if self.task_index is not None else int(_env("SLURM_ARRAY_TASK_ID", _env(
            "PBS_ARRAY_INDEX", 0)))
        tc = self.task_count if self.task_count is not None else int(_env("SLURM_ARRAY_TASK_COUNT", 1))
        return ti, tc


class Pipeline:
    def __init__(self, settings: Settings, root: Path):
        self.s = settings
        self.root = Path(root).resolve()
        os.environ["UE_RECOVERY_ROOT"] = str(self.root)
        os.environ.setdefault("UE_OUTPUT_DIR", str(self.root / "outputs"))
        self.out = Path(os.environ["UE_OUTPUT_DIR"]).resolve()
        if self.s.retrain_surrogates != "none":
            os.environ["UE_MODELS_DIR"] = str(self.out / "models_retrained")
        # single-threaded numerical libraries inside every worker process (the parallelism is across processes)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(k, "1")
        os.environ.setdefault("NUMBA_CACHE_DIR", str(self.out / ".numba_cache"))
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["PYTHONPATH"] = str(self.root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
        if str(self.root / "src") not in sys.path:
            sys.path.insert(0, str(self.root / "src"))
        self.logs = self.out / "logs"
        for d in (self.out / "figures", self.out / "tables", self.out / "results", self.logs / "stages",
                  self.logs / "notebooks", self.logs / "slurm", self.logs / "environment"):
            d.mkdir(parents=True, exist_ok=True)
        jid = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID")
        ti, tc = self.s.resolved_task()
        self.tag = self.s.tag or (f"job{jid}" + (f"_task{ti}" if tc > 1 or os.environ.get("SLURM_ARRAY_TASK_ID")
                                                 else "") if jid else time.strftime("interactive_%Y%m%d_%H%M%S"))
        self.status_file = self.logs / "stage_status.jsonl"
        (self.logs / "run_settings").mkdir(parents=True, exist_ok=True)
        (self.logs / "run_settings" / f"settings_{self.tag}.json").write_text(
            json.dumps(dict(asdict(self.s), resolved_jobs=self.s.resolved_jobs(), task=self.s.resolved_task(),
                            batch=in_batch_job(), output_dir=str(self.out),
                            models_dir=os.environ.get("UE_MODELS_DIR", str(self.root / "models"))), indent=2))

    # ------------------------------------------------------------------ logging
    def say(self, msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if in_batch_job():                       # also straight into the scheduler's log file, live
            try:
                sys.__stdout__.write(line + "\n")
                sys.__stdout__.flush()
            except Exception:  # noqa: BLE001
                pass
        with open(self.logs / f"pipeline_{self.tag}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def enabled(self, stage: str) -> bool:
        return stage in self.s.stages

    @contextmanager
    def stage(self, name: str):
        if not self.enabled(name):
            print(f"(stage '{name}' not selected; skipped)")
            yield False
            return
        t0 = time.time()
        self.say(f"=== stage {name}: start ({self.tag})")
        status = "completed"
        try:
            yield True
        except Exception as e:
            status = f"failed: {type(e).__name__}: {e}"
            raise
        finally:
            rec = dict(stage=name, tag=self.tag, status=status, seconds=round(time.time() - t0, 1),
                       finished=time.strftime("%Y-%m-%d %H:%M:%S"), profile=self.s.profile)
            with open(self.status_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.say(f"=== stage {name}: {status} after {rec['seconds']:.0f} s")

    def heavy_guard(self, what: str):
        """Refuse to start a long computation on a login node unless explicitly allowed (cluster policy)."""
        if in_batch_job() or self.s.profile in ("smoke", "revision_smoke") or self.s.allow_heavy_on_login_node:
            return
        raise RuntimeError(f"'{what}' with profile '{self.s.profile}' must run inside a scheduler job (sbatch), not on "
                           "a login node. Submit it with hpc/submit_pipeline.sh (or set "
                           "ALLOW_HEAVY_ON_LOGIN_NODE = True if you are on an interactive compute node).")

    # ------------------------------------------------------------------ commands
    def run(self, cmd: list, name: str, ok_codes=(0,), warn_codes=(), env: dict | None = None, echo_every: float = 60,
            progress=None, tail: int = 25) -> int:
        """Run a pipeline script; full output goes to outputs/logs/stages/<tag>_<name>.log. Lines with
        'error'/'warning'/'==' are echoed; `progress()` (if given) is printed every echo_every seconds."""
        log = self.logs / "stages" / f"{self.tag}_{name}.log"
        full_env = {**os.environ, **(env or {})}
        self.say(f"$ {' '.join(map(str, cmd))}   (log: {log.relative_to(self.out)})")
        t0 = time.time()
        last = [t0]
        lines = []
        with open(log, "a", encoding="utf-8") as fh:
            p = subprocess.Popen([str(c) for c in cmd], cwd=self.root, env=full_env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace")
            stop = threading.Event()

            def ticker():
                while not stop.wait(5):
                    if progress is not None and time.time() - last[0] >= echo_every:
                        last[0] = time.time()
                        try:
                            self.say(f"{name}: {progress()} | elapsed {time.time() - t0:,.0f} s")
                        except Exception as e:  # noqa: BLE001
                            self.say(f"{name}: progress unavailable ({e})")
            th = threading.Thread(target=ticker, daemon=True)
            th.start()
            for line in p.stdout:
                fh.write(line)
                fh.flush()
                lines.append(line.rstrip())
                if len(lines) > 400:
                    lines = lines[-200:]
                low = line.lower()
                if any(k in low for k in ("error", "traceback", "warning:", "==", "!!", "estimate", "profile ",
                                          "task ", "wrote", "plan ")) and "warnings.warn" not in low:
                    print(line.rstrip(), flush=True)
            rc = p.wait()
            stop.set()
        if tail:
            print("--- last lines ---\n" + "\n".join(lines[-tail:]))
        if rc in warn_codes:
            self.say(f"{name}: finished with warnings (exit code {rc}); see {log}")
            return rc
        if rc not in ok_codes:
            raise RuntimeError(f"{name} failed (exit code {rc}); see {log}")
        self.say(f"{name}: done in {time.time() - t0:,.0f} s")
        return rc

    def py(self, script: str, *args, name=None, **kw) -> int:
        return self.run([sys.executable, "-u", str(self.root / "scripts" / script), *map(str, args)],
                        name or Path(script).stem, **kw)

    # ------------------------------------------------------------------ outputs
    def stage_table(self):
        import pandas as pd
        if not self.status_file.exists():
            return pd.DataFrame()
        rows = [json.loads(x) for x in self.status_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        return pd.DataFrame(rows)

    def package(self, include_raw_runs: bool = False) -> list:
        """Checksummed manifest of the outputs and zip archives for download."""
        import hashlib
        import pandas as pd
        rows = []
        skip = (".numba_cache", "oracle_cache", "oracle_cache_e4", "oracle_cache_v1", "oracle_cache_r5", "downloads",
                "_chunks")
        for p in sorted(self.out.rglob("*")):
            if p.is_file() and not any(s in p.parts for s in skip) and p.suffix != ".zip":
                h = hashlib.sha256(p.read_bytes()).hexdigest() if p.stat().st_size < 2e9 else ""
                rows.append(dict(path=p.relative_to(self.out).as_posix(), bytes=p.stat().st_size, sha256=h))
        pd.DataFrame(rows).to_csv(self.out / "OUTPUT_MANIFEST.csv", index=False)
        dl = self.out / "downloads"
        dl.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        made = []
        base = dl / f"ISE571_v2_results_{self.s.profile}_{stamp}"
        tmp = dl / f"_staging_{stamp}"
        tmp.mkdir()
        for sub in ("figures", "tables", "logs"):
            if (self.out / sub).exists():
                shutil.copytree(self.out / sub, tmp / sub, ignore=shutil.ignore_patterns("*.ipynb"))
        for sub in ("analysis", "evaluation", "surrogate", "lambda", "regression", "comparison"):
            if (self.out / "results" / sub).exists():
                shutil.copytree(self.out / "results" / sub, tmp / "results" / sub)
        for f in ("OUTPUT_MANIFEST.csv",):
            shutil.copy2(self.out / f, tmp / f)
        cert = self.out / "results" / "reference" / "certified_optima.csv"
        if cert.exists():                         # the certified optima (the state tables are too large)
            (tmp / "results" / "reference").mkdir(parents=True, exist_ok=True)
            shutil.copy2(cert, tmp / "results" / "reference" / cert.name)
        made.append(shutil.make_archive(str(base), "zip", tmp))
        shutil.rmtree(tmp)
        if include_raw_runs and (self.out / "results" / "runs").exists():
            made.append(shutil.make_archive(str(dl / f"ISE571_raw_runs_{self.s.profile}_{stamp}"), "zip",
                                            self.out / "results", "runs"))
        return made


def load_settings_from_env() -> Settings:
    """Defaults of the notebook's parameter cell: environment variables set by the job scripts."""
    def lst(name, default=""):
        v = _env(name, default)
        return [x.strip() for x in str(v).replace(";", ",").split(",") if x.strip()]
    return Settings(
        profile=_env("UE_PROFILE", "revision_smoke"),
        stages=lst("UE_STAGES", ",".join(STAGE_ORDER)),
        n_jobs=int(_env("UE_JOBS", 0)),
        task_index=int(_env("UE_TASK_INDEX", -1)) if _env("UE_TASK_INDEX", "") != "" else None,
        task_count=int(_env("UE_TASK_COUNT", -1)) if _env("UE_TASK_COUNT", "") != "" else None,
        experiments=lst("UE_EXPERIMENTS"), exclude_experiments=lst("UE_EXCLUDE_EXPERIMENTS"),
        networks=lst("UE_NETWORKS"),
        recompute_references=_env_bool("UE_RECOMPUTE_REFERENCES", False),
        retrain_surrogates=_env("UE_RETRAIN_SURROGATES", "none"),
        rebuild_data=_env_bool("UE_REBUILD_DATA", False), run_tests=_env_bool("UE_RUN_TESTS", True),
        allow_heavy_on_login_node=_env_bool("UE_ALLOW_HEAVY_ON_LOGIN_NODE", False),
        display_figures=_env_bool("UE_DISPLAY_FIGURES", not in_batch_job()),
        package_raw_runs=_env_bool("UE_PACKAGE_RAW_RUNS", False), device=_env("UE_DEVICE", "auto"),
        tag=_env("UE_TAG", ""), reuse_v1_cache=_env_bool("UE_REUSE_V1_CACHE", True))
