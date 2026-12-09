"""Atomic certificate export and deterministic, conflict-checking shard merge."""
import csv
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ue_recovery.config import RESULTS_DIR

SCHEMA = 'network scenario_id n K optimum list_schedule_optimum method certified_optimal regular max_regularity_violation solution penalty_per_trip tstt0 table_solver_seconds seconds max_gap penalty_factor source'.split()
KEY = ('network', 'scenario_id', 'K', 'penalty_factor')
NUMERIC = {'optimum', 'list_schedule_optimum', 'max_regularity_violation', 'penalty_per_trip', 'tstt0', 'table_solver_seconds', 'max_gap'}


def primary_path():
    return RESULTS_DIR / 'reference' / 'certified_optima.csv'


def task_path():
    name = os.environ.get('UE_CERTIFICATE_SHARD')
    if not name:
        return primary_path()
    if Path(name).name != name or not name.endswith('.csv'):
        raise ValueError('invalid UE_CERTIFICATE_SHARD')
    return primary_path().parent / '_certificates' / name


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or set(reader.fieldnames) != set(SCHEMA) or len(reader.fieldnames) != len(SCHEMA):
            raise ValueError(f'{path}: unexpected certificate schema {reader.fieldnames}')
        rows = list(reader)
        if any(None in r or any(v is None for v in r.values()) for r in rows):
            raise ValueError(f'{path}: malformed row')
        return reader.fieldnames, rows


def key(r):
    k = float(r['K']); p = float(r['penalty_factor'])
    if not math.isfinite(k) or not k.is_integer() or k < 1 or not math.isfinite(p):
        raise ValueError(f'invalid certificate key: {r}')
    return str(r['network']), str(r['scenario_id']), int(k), p


def close(a, b):
    if str(a).strip().lower() in ('', 'nan') or str(b).strip().lower() in ('', 'nan'):
        return str(a).strip().lower() in ('', 'nan') and str(b).strip().lower() in ('', 'nan')
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)


def check_duplicate(a, b):
    # Timing of the DP/export and provenance can legitimately change on a retry.
    # State-table solver seconds and the scientific diagnostics are compared.
    diffs = []
    for field in SCHEMA:
        if field in KEY or field in ('seconds', 'source'):
            continue
        if field in NUMERIC:
            same = close(a[field], b[field])
        elif field == 'solution':
            same = sorted(json.loads(a[field])) == sorted(json.loads(b[field]))
        elif field == 'n':
            same = int(a[field]) == int(b[field])
        else:
            same = str(a[field]).strip() == str(b[field]).strip()
        if not same:
            diffs.append(field)
    if diffs:
        raise ValueError(f'Conflicting duplicate certificate {key(a)}: {diffs}')


def combine(groups):
    seen = {}
    for group in groups:
        for row in group:
            k = key(row)
            if k in seen:
                check_duplicate(seen[k], row)
            else:
                seen[k] = row
    return list(seen.values())


def atomic_rows(path, fields, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            w.writeheader(); w.writerows(rows)
            f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def backup(path):
    path = Path(path)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = path.with_name(f'{path.name}.before_{stamp}.bak')
    shutil.copy2(path, dest)
    print(f'Backup: {dest}', flush=True)
    return dest


def merge():
    primary = primary_path()
    shards = sorted((primary.parent / '_certificates').glob('*.csv'))
    if not primary.exists() and not shards:
        print('WARNING: no primary reference CSV or shards; no certificates to merge')
        return
    fields, old = read_rows(primary) if primary.exists() else (None, [])
    groups = [old]
    for shard in shards:
        sf, rows = read_rows(shard)
        fields = fields or sf
        groups.append(rows)
    merged = combine(groups)
    if merged != old or not primary.exists():
        if primary.exists(): backup(primary)
        atomic_rows(primary, fields, merged)
    default = [r for r in merged if key(r)[3] == 50 and str(r['certified_optimal']).lower() == 'true']
    print(f'Merged {len(shards)} task shard(s): {len(merged)} total rows; {len(default)} certified at factor 50')
    print('Factor 50 by network:', {n: sum(r['network']==n for r in default) for n in sorted({r['network'] for r in default})})
    if sum(r['network']=='Anaheim' and int(r['K'])==1 and int(r['n'])==20 for r in default) < 4:
        print('WARNING: fewer than four Anaheim R4 certificates; analysis may be partial (afterany dependency).')


if __name__ == '__main__':
    merge()
