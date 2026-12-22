"""Official Fast Downward planner wrapper with thread-safe plan caching."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from experiments.studies.action_models import (
    export_pddl,
    pack_bits,
    predict_csam_batch,
)

DOWNWARD_PY = Path(os.environ.get('FAST_DOWNWARD_PY') or shutil.which('fast-downward.py')
                   or Path(__file__).resolve().parents[2] / 'tools/downward/fast-downward.py').expanduser().resolve()
FD_PYTHON = Path(os.environ.get('FD_PYTHON', sys.executable))

# Fast Downward driver/returncodes.py. None denotes our own wall-clock timeout,
# distinct from a process killed by a signal (e.g. an external OOM kill).
NO_PLAN_STATUS = {None: 'timeout', 21: 'timeout', 23: 'timeout',
                  10: 'unsolvable', 11: 'unsolvable', 12: 'incomplete', 13: 'unsolvable_within_bound'}
PLAN_CODES = {0, 1, 2, 3, None, 21, 23}
FD_CONFIGS: dict[str, list[str]] = {
    'lama_first': ['--alias', 'lama-first'],
    'seq_sat_lama_2011': ['--alias', 'seq-sat-lama-2011'],
    'astar_blind': ['--search', 'astar(blind())'],
    'astar_hmax': ['--search', 'astar(hmax())'],
}


class FastDownwardError(RuntimeError):
    """A driver or plan error, not an unsuccessful planning attempt."""


def _valid_result(res: dict[str, Any]) -> bool:
    rc = res['returncode']
    if res['solved']:
        return (rc in PLAN_CODES and res['status'] == 'solved' and bool(res['actions'])
                and res['plan_len'] == len(res['actions']))
    return (rc in NO_PLAN_STATUS and res['status'] == NO_PLAN_STATUS[rc]
            and res['actions'] is None and res['plan_len'] is None)


def _output_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    return value or ''


def bits_hex(bits: np.ndarray) -> str:
    b = np.asarray(bits, dtype=np.uint8)
    packed = int(sum(int(b[i]) << i for i in range(len(b))))
    width = (len(b) + 3) // 4
    return f'{packed:0{width}x}'


class PlanCache:
    """SQLite-backed deterministic planner query cache (WAL mode for 24-worker safety)."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        conn.execute('PRAGMA busy_timeout=60000;')
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute('PRAGMA journal_mode=WAL;')
                conn.execute('PRAGMA synchronous=NORMAL;')
                conn.execute(
                    '''
                    CREATE TABLE IF NOT EXISTS plans (
                        cache_key TEXT PRIMARY KEY,
                        model_hash TEXT NOT NULL,
                        config TEXT NOT NULL,
                        timeout_s REAL NOT NULL,
                        init_hex TEXT NOT NULL,
                        goal_hex TEXT NOT NULL,
                        status TEXT NOT NULL,
                        solved INTEGER NOT NULL,
                        actions_json TEXT,
                        plan_len INTEGER,
                        translator_ms REAL,
                        search_ms REAL,
                        total_fd_ms REAL,
                        wall_ms REAL,
                        returncode INTEGER
                    )
                    '''
                )

    @staticmethod
    def make_key(model_hash: str, config: str, timeout_s: float, init_hex: str, goal_hex: str) -> str:
        raw = f'{model_hash}|{config}|{timeout_s:.3f}|{init_hex}|{goal_hex}'
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                '''
                SELECT status, solved, actions_json, plan_len,
                       translator_ms, search_ms, total_fd_ms, wall_ms, returncode
                FROM plans WHERE cache_key = ?
                ''',
                (key,),
            ).fetchone()
        if row is None:
            return None
        result = dict(
            status=row[0],
            solved=bool(row[1]),
            actions=json.loads(row[2]) if row[2] is not None else None,
            plan_len=row[3],
            translator_ms=row[4],
            search_ms=row[5],
            total_fd_ms=row[6],
            wall_ms=row[7],
            returncode=row[8],
            cache_hit=True,
        )
        # Ignore legacy error_rc entries and timeouts inferred from log text.
        return result if _valid_result(result) else None

    def put(self, key: str, model_hash: str, config: str, timeout_s: float, init_hex: str, goal_hex: str, res: dict[str, Any]) -> None:
        if not _valid_result(res):
            raise FastDownwardError(f"Cannot cache {res['status']} (rc={res['returncode']})")
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    '''
                    INSERT OR REPLACE INTO plans (
                        cache_key, model_hash, config, timeout_s, init_hex, goal_hex,
                        status, solved, actions_json, plan_len,
                        translator_ms, search_ms, total_fd_ms, wall_ms, returncode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        key,
                        model_hash,
                        config,
                        float(timeout_s),
                        init_hex,
                        goal_hex,
                        res['status'],
                        int(res['solved']),
                        json.dumps(res['actions']) if res['actions'] is not None else None,
                        res['plan_len'],
                        res['translator_ms'],
                        res['search_ms'],
                        res['total_fd_ms'],
                        res['wall_ms'],
                        res['returncode'],
                    ),
                )


def _find_plan_files_desc(tmp_path: Path, plan_f: Path) -> list[Path]:
    candidates = []
    if plan_f.exists():
        candidates.append((0, plan_f))
    for p in tmp_path.glob(f'{plan_f.name}.*'):
        m = re.fullmatch(re.escape(plan_f.name) + r'\.(\d+)', p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    candidates.sort(reverse=True)
    return [p for _, p in candidates]


def verify_model_plan(model: dict[str, Any], init_bits: np.ndarray, goal_bits: np.ndarray, actions: list[int]) -> bool:
    state = np.asarray(init_bits, dtype=np.uint8).copy()
    for a in actions:
        if not 0 <= a < len(model['actions']):
            return False
        app, nxt = predict_csam_batch(model, state, int(a))
        if not app:
            return False
        state = nxt
    return bool(np.array_equal(state, np.asarray(goal_bits, dtype=np.uint8)))


def solve_with_fast_downward(
    model: dict[str, Any],
    init_bits: np.ndarray,
    goal_bits: np.ndarray,
    config: str = 'lama_first',
    timeout_s: float = 10.0,
    cache: PlanCache | None = None,
) -> dict[str, Any]:
    """Solve a PDDL planning query using official Fast Downward."""
    if config not in FD_CONFIGS:
        raise ValueError(f'Unknown FD config: {config}')

    init_b = np.asarray(init_bits, dtype=np.uint8)
    goal_b = np.asarray(goal_bits, dtype=np.uint8)
    if np.array_equal(init_b, goal_b):
        return dict(
            status='trivial_goal',
            solved=True,
            actions=[],
            plan_len=0,
            translator_ms=0.0,
            search_ms=0.0,
            total_fd_ms=0.0,
            wall_ms=0.0,
            returncode=0,
            cache_hit=False,
        )

    init_hex = bits_hex(init_b)
    goal_hex = bits_hex(goal_b)
    cache_key = None
    if cache is not None:
        cache_key = PlanCache.make_key(model['model_hash'], config, timeout_s, init_hex, goal_hex)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    domain_pddl, problem_pddl = export_pddl(model, init_b, goal_b, domain_name='puzzle')
    flags = FD_CONFIGS[config]

    with tempfile.TemporaryDirectory(prefix='fd_plan_') as tmp:
        tmp_path = Path(tmp)
        dom_f = tmp_path / 'domain.pddl'
        prob_f = tmp_path / 'problem.pddl'
        sas_f = tmp_path / 'output.sas'
        plan_f = tmp_path / 'sas_plan'
        dom_f.write_text(domain_pddl)
        prob_f.write_text(problem_pddl)

        limit_str = f'{int(round(timeout_s))}s' if float(timeout_s).is_integer() else f'{timeout_s:.2f}s'
        cmd = [
            str(FD_PYTHON),
            str(DOWNWARD_PY),
            '--overall-time-limit',
            limit_str,
            '--sas-file',
            str(sas_f),
            '--plan-file',
            str(plan_f),
        ]
        if flags[0] == '--alias':
            cmd += flags + [str(dom_f), str(prob_f)]
        else:
            cmd += [str(dom_f), str(prob_f)] + flags

        fd_env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=tmp_path, env=fd_env, capture_output=True, timeout=timeout_s + 15.0)
            stdout = _output_text(proc.stdout) + '\n' + _output_text(proc.stderr)
            rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = _output_text(exc.stdout) + '\n' + _output_text(exc.stderr)
            rc = None
        except OSError as exc:
            raise FastDownwardError(f'Failed to start {FD_PYTHON} {DOWNWARD_PY}: {exc}') from exc
        wall_ms = (time.monotonic() - t0) * 1000.0

        tr_m = re.search(r'Done!\s*\[[0-9.]+s CPU,\s*([0-9.]+)s wall-clock\]', stdout)
        sr_m = re.findall(r'Search time:\s*([0-9.]+)s', stdout)
        tot_m = re.findall(r'Total time:\s*([0-9.]+)s', stdout)
        translator_ms = float(tr_m.group(1)) * 1000.0 if tr_m else None
        search_ms = sum(float(x) for x in sr_m) * 1000.0 if sr_m else None
        total_fd_ms = sum(float(x) for x in tot_m) * 1000.0 if tot_m else None

        plan_candidates = _find_plan_files_desc(tmp_path, plan_f)
        allowed = PLAN_CODES if plan_candidates else NO_PLAN_STATUS
        if rc not in allowed:
            raise FastDownwardError(
                f'{config} failed (rc={rc}, plan files={len(plan_candidates)}): {stdout[-1500:].strip()}'
            )

        valid_actions = None
        for idx, chosen_plan in enumerate(plan_candidates):
            plan_text = chosen_plan.read_text()
            try:
                parsed = []
                for line in plan_text.splitlines():
                    s = line.strip()
                    if not s or s.startswith(';'):
                        continue
                    m = re.fullmatch(r'\(act_(\d+)\s*\)', s)
                    if not m:
                        raise FastDownwardError(f'Unexpected plan action line: {s}')
                    parsed.append(int(m.group(1)))
                if not verify_model_plan(model, init_b, goal_b, parsed):
                    raise FastDownwardError('FD returned a plan invalid under the input model')
            except FastDownwardError:
                # A timeout can interrupt even the first write. A complete plan
                # with a cost footer must still validate, regardless of the exit code.
                interrupted = rc in (None, 21, 23) or (rc in (1, 2, 3) and len(plan_candidates) > 1)
                if idx == 0 and interrupted and not re.search(r'(?m)^; cost =', plan_text):
                    continue
                raise
            valid_actions = parsed
            break

        solved = valid_actions is not None
        res = dict(
            status='solved' if solved else NO_PLAN_STATUS[rc],
            solved=solved,
            actions=valid_actions,
            plan_len=len(valid_actions) if solved else None,
            translator_ms=translator_ms,
            search_ms=search_ms,
            total_fd_ms=total_fd_ms,
            wall_ms=wall_ms,
            returncode=rc,
            cache_hit=False,
        )

    if cache is not None and cache_key is not None:
        cache.put(cache_key, model['model_hash'], config, timeout_s, init_hex, goal_hex, res)
    return res
