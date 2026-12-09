"""Record the software and hardware of the current machine/job (Linux HPC nodes, macOS, Windows).

    python scripts/write_environment.py --out outputs/logs/environment/environment_<stage>.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import LOGS_DIR  # noqa: E402
from ue_recovery.hpc import write_environment  # noqa: E402

if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else LOGS_DIR / "environment" / \
        "environment.json"
    if not out.is_absolute():
        out = ROOT / out
    rep = write_environment(out)
    print(json.dumps({k: rep[k] for k in ("hostname", "python", "cpu_model", "usable_cpus", "memory_gb", "gpu",
                                          "libc")}, indent=1))
    print("wrote", out)
