#!/usr/bin/env python3
"""Appendix D.1 (planning evaluation): Abstract planning benchmark (221 tasks) and 8-model closed-loop MuJoCo evaluation.

Compares Ours (GF(2) algebraic planning) against:
- Oracle PDDL + Fast Downward (lama_first, seq_sat_lama_2011, astar_blind, astar_hmax)
- Conditional-SAM (ICAPS 2024) + Fast Downward (lama_first)
- Greedy Bit-Hamming planner (1-step myopic)

All closed-loop planners share the exact 8 frozen Puzzle 4x6 canonical actors (seeds 2501-2508),
exact paired resets, H=1000 budget, H_o=48 option limit, and 1 zero-action on timeout.
"""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import pickle
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies.action_models import (
    build_oracle_puzzle_model,
    predict_csam_batch,
)
from experiments.studies.fd_planner import (
    FastDownwardError,
    NO_PLAN_STATUS,
    PlanCache,
    solve_with_fast_downward,
    verify_model_plan,
)

SOPS_DIR = ROOT / 'examples/puzzle_evaluation'
COMP_DIR = ROOT / 'examples/composition'
ACTOR_CFG_PATH = ROOT / 'experiments/puzzle_actor_config.json'
DICT_NPZ = ROOT / 'examples/puzzle_data/puzzle_4x6/effect_dictionary.npz'
SAVED_ACTION_MODELS = ROOT / 'results/studies/model_learning/saved_models'
OUT_DIR = ROOT / 'results/studies/planning_eval'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def decode_bits(obs: np.ndarray, n: int = 24) -> np.ndarray:
    arr = np.asarray(obs)
    if arr.shape[-1] != 19 + 4 * n or not np.isfinite(arr).all():
        raise ValueError(f'Invalid observation shape {arr.shape} or nonfinite value')
    pairs = arr[..., 19:].reshape(*arr.shape[:-1], n, 4)[..., :2]
    if np.max(np.abs(pairs.sum(-1) - 1.0)) > 1e-5 or np.any(np.abs(pairs[..., 0] - pairs[..., 1]) < 0.5):
        raise ValueError('Invalid semantic one-hot pairs')
    return np.argmax(pairs, -1).astype(np.uint8)


def load_dictionary() -> tuple[np.ndarray, np.ndarray]:
    with np.load(DICT_NPZ) as d:
        prototypes = np.asarray(d['prototypes'], dtype=np.uint8)
        inverse = np.asarray(d['inverse'], dtype=np.uint8)
    assert prototypes.shape == (24, 24)
    assert np.array_equal((inverse @ prototypes.T) & 1, np.eye(24, dtype=np.uint8))
    return prototypes, inverse


def load_canonical_actor(replica: int):
    import jax
    from experiments.puzzle_skill_iql import load_actor

    jax.config.update('jax_default_matmul_precision', 'highest')
    return load_actor('puzzle_4x6', replica)


def load_all_221_tasks() -> list[dict[str, Any]]:
    """Return all 221 Puzzle 4x6 evaluation tasks across the 4 panels."""
    out = []
    sops_tasks = json.loads((SOPS_DIR / 'tasks/puzzle_4x6/variant_0/tasks.json').read_text())
    for t in sops_tasks:
        if t['panel'] in ('official', 'new_targets'):
            out.append(dict(
                panel=t['panel'],
                task_id=int(t['task']),
                rank=int(t['rank']),
                condition=t['panel'],
                init_bits=np.asarray(t['init_button_states'], dtype=np.uint8),
                goal_bits=np.asarray(t['goal_button_states'], dtype=np.uint8),
                raw_task=t,
            ))
    comp_tasks = json.loads((COMP_DIR / 'tasks.json').read_text())
    for t in comp_tasks:
        if t['panel'] in ('primary', 'long'):
            panel_name = f"composition_{t['panel']}"
            out.append(dict(
                panel=panel_name,
                task_id=int(t['task']),
                rank=int(t['rank']),
                condition=t['condition'],
                init_bits=np.asarray(t['init_button_states'], dtype=np.uint8),
                goal_bits=np.asarray(t['goal_button_states'], dtype=np.uint8),
                raw_task=t,
            ))
    assert len(out) == 221
    return out


def abstract_rollout_greedy_hamming(prototypes: np.ndarray, init_b: np.ndarray, goal_b: np.ndarray, max_steps: int = 100) -> dict[str, Any]:
    """Myopic 1-step planner minimizing bit Hamming distance to goal."""
    t0 = time.perf_counter()
    cur = init_b.copy()
    actions = []
    n = len(prototypes)
    for _ in range(max_steps):
        if np.array_equal(cur, goal_b):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return dict(solved=True, status='solved', actions=actions, plan_len=len(actions), search_ms=dt_ms, translator_ms=0.0, wall_ms=dt_ms)
        dists = [int(np.sum((cur ^ prototypes[j]) != goal_b)) for j in range(n)]
        best_j = int(np.argmin(dists))
        actions.append(best_j)
        cur = cur ^ prototypes[best_j]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    solved = bool(np.array_equal(cur, goal_b))
    return dict(
        solved=solved,
        status='solved' if solved else 'horizon_limit',
        actions=actions if solved else None,
        plan_len=len(actions) if solved else None,
        search_ms=dt_ms,
        translator_ms=0.0,
        wall_ms=dt_ms,
    )


class PlannerExecutor:
    """Shared local-actor executor supporting Ours (GF(2)), Fast Downward plan monitoring, and Greedy Hamming."""

    def __init__(
        self,
        actor_fn,
        prototypes: np.ndarray,
        goal_bits: np.ndarray,
        cursor: int,
        *,
        planner_kind: str,
        inverse: np.ndarray | None = None,
        fd_model: dict[str, Any] | None = None,
        fd_config: str = 'lama_first',
        fd_timeout_s: float = 10.0,
        fd_cache: PlanCache | None = None,
        option_horizon: int = 48,
        action_dim: int = 5,
    ):
        assert planner_kind in ('ours_gf2', 'greedy_hamming', 'plan_monitored_fd')
        if planner_kind == 'ours_gf2':
            assert inverse is not None
        if planner_kind == 'plan_monitored_fd':
            assert fd_model is not None

        self.actor = actor_fn
        self.prototypes = np.asarray(prototypes, dtype=np.uint8)
        self.n = len(self.prototypes)
        self.goal = np.asarray(goal_bits, dtype=np.uint8)
        self.cursor = int(cursor)
        self.planner_kind = planner_kind
        self.inverse = inverse
        self.fd_model = fd_model
        self.fd_config = fd_config
        self.fd_timeout_s = float(fd_timeout_s)
        self.fd_cache = fd_cache
        self.option_horizon = int(option_horizon)
        self.action_dim = int(action_dim)

        self.active: int | None = None
        self.age = 0
        self.steps = 0
        self.previous: np.ndarray | None = None
        self.previous_source: str | None = None
        self.start: np.ndarray | None = None
        self.begin = 0
        self.queue: list[int] = []
        self.failed: set[int] = set()
        self.options: list[dict[str, Any]] = []

        # Plan monitoring state for FD
        self.plan: list[int] = []
        self.expected_next: np.ndarray | None = None
        self.same_state_timeouts = 0

        # Accounting counters
        self.actor_calls = 0
        self.zero_actions = 0
        self.planner_queries = 0
        self.planner_cache_hits = 0
        self.planner_replans = 0
        self.planner_failures = 0
        self.stop_reason: str | None = None

    def close(self, current: np.ndarray, reason: str) -> None:
        self.options.append(dict(
            invocation=len(self.options),
            requested=int(self.active),
            start_step=self.begin,
            end_step=self.steps,
            actions=self.age,
            termination=reason,
            requested_effect_realized=int(np.array_equal(self.start ^ current, self.prototypes[self.active])),
        ))
        if reason == 'timeout':
            self.failed.add(self.active)
            if self.planner_kind == 'ours_gf2' and self.queue:
                self.queue.append(self.queue.pop(0))
            elif self.planner_kind == 'plan_monitored_fd':
                # Rotate timed-out action as far back as model preconditions allow (matching Ours queue rotation)
                act_id = int(self.active)
                rotated = None
                for pos in range(len(self.plan), 0, -1):
                    cand = self.plan[:pos] + [act_id] + self.plan[pos:]
                    if verify_model_plan(self.fd_model, current, self.goal, cand):
                        rotated = cand
                        break
                self.plan = rotated if rotated is not None else ([act_id] + self.plan)
                self.expected_next = None
                self.same_state_timeouts += 1
        elif reason == 'event':
            self.failed.clear()
            self.queue = []
            if self.planner_kind == 'plan_monitored_fd':
                self.same_state_timeouts = 0
                if self.expected_next is None or not np.array_equal(current, self.expected_next):
                    self.plan = []
                self.expected_next = None
        self.active = None
        self.age = 0

    def _replan_fd(self, current: np.ndarray) -> bool:
        res = solve_with_fast_downward(
            self.fd_model, current, self.goal, config=self.fd_config,
            timeout_s=self.fd_timeout_s, cache=self.fd_cache,
        )
        self.planner_queries += 1
        self.planner_cache_hits += int(res.get('cache_hit', False))
        self.planner_replans += 1
        if not res['solved'] and res['status'] in NO_PLAN_STATUS.values():
            self.planner_failures += 1
            self.stop_reason = f"planner_{res['status']}"
            return False
        if not res['solved'] or not res['actions']:
            raise FastDownwardError(f"Invalid planner response: {res['status']}")
        self.plan = list(res['actions'])
        return True

    def _next_request_fd(self, current: np.ndarray) -> int | None:
        if not self.plan and not self._replan_fd(current):
            return None
        chosen = int(self.plan.pop(0))
        app, expected = predict_csam_batch(self.fd_model, current, chosen)
        if not app:
            # Replan once if a suffix has become inapplicable.
            self.plan = []
            if not self._replan_fd(current):
                return None
            chosen = int(self.plan.pop(0))
            app, expected = predict_csam_batch(self.fd_model, current, chosen)
            if not app:
                raise FastDownwardError('First action of a freshly verified plan is inapplicable')
        self.expected_next = expected
        return chosen

    def action(self, obs: np.ndarray, done: bool = False) -> np.ndarray | None:
        current = decode_bits(obs, self.n)
        changed = self.previous is not None and not np.array_equal(current, self.previous)
        self.previous = current.copy()
        if self.previous_source == 'zero' and changed:
            self.queue = []
            self.failed.clear()
            if self.planner_kind == 'plan_monitored_fd':
                self.plan = []
                self.expected_next = None
                self.same_state_timeouts = 0

        if self.active is not None:
            if changed:
                self.close(current, 'event')
            elif self.age >= self.option_horizon:
                self.close(current, 'timeout')
                if not done and not np.array_equal(current, self.goal):
                    self.steps += 1
                    self.zero_actions += 1
                    self.previous_source = 'zero'
                    return np.zeros(self.action_dim, dtype=np.float32)

        if done or np.array_equal(current, self.goal):
            if self.active is not None:
                self.close(current, 'episode-end-noevent')
            return None

        if self.active is None:
            if self.planner_kind == 'ours_gf2':
                if not self.queue:
                    useful = np.flatnonzero((self.inverse @ (current ^ self.goal)) & 1)
                    self.queue = sorted(map(int, useful), key=lambda j: (j - self.cursor) % self.n)
                if not self.queue:
                    raise RuntimeError('Nonterminal state with no algebraic residual')
                chosen = self.queue[0]
            elif self.planner_kind == 'greedy_hamming':
                if len(self.failed) == self.n:
                    self.failed.clear()
                available = [j for j in range(self.n) if j not in self.failed]
                chosen = min(
                    available,
                    key=lambda j: (int(np.sum((current ^ self.prototypes[j]) != self.goal)), (j - self.cursor) % self.n),
                )
            else:
                chosen = self._next_request_fd(current)
                if chosen is None:
                    return None
            self.active = chosen
            self.begin = self.steps
            self.start = current.copy()
            self.age = 0

        action = np.asarray(self.actor(obs, self.prototypes[self.active].astype(np.float32)))
        if action.shape != (self.action_dim,) or not np.all(np.isfinite(action)):
            raise FloatingPointError('Invalid local actor output')
        self.steps += 1
        self.age += 1
        self.actor_calls += 1
        self.previous_source = 'actor'
        return np.clip(action, -1.0, 1.0)


def _load_saved_csam(name: str, m_label: str, draw: int = 0) -> dict[str, Any]:
    path = SAVED_ACTION_MODELS / f'{name}_m{m_label}_d{draw}.pkl.gz'
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


_ABSTRACT_CACHE: PlanCache | None = None


def _init_abstract_worker():
    global _ABSTRACT_CACHE
    _ABSTRACT_CACHE = PlanCache(OUT_DIR / 'abstract_plan_cache.sqlite')


def _abstract_worker(job: dict[str, Any]) -> dict[str, Any]:
    proto = job['prototypes']
    inv = job['inverse']
    init_b = job['init_bits']
    goal_b = job['goal_bits']
    method = job['method']
    cache = _ABSTRACT_CACHE or PlanCache(OUT_DIR / 'abstract_plan_cache.sqlite')

    if method == 'ours_gf2':
        t0 = time.perf_counter()
        x = (inv @ (init_b ^ goal_b)) & 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        plen = int(x.sum())
        return dict(
            panel=job['panel'], task_id=job['task_id'], rank=job['rank'], condition=job['condition'],
            method=method, solved=True, status='solved', plan_len=plen,
            len_ratio=float(plen) / max(job['rank'], 1),
            translator_ms=0.0, search_ms=dt_ms, wall_ms=dt_ms, true_goal_reached=True,
        )
    if method == 'greedy_hamming':
        res = abstract_rollout_greedy_hamming(proto, init_b, goal_b, max_steps=100)
        return dict(
            panel=job['panel'], task_id=job['task_id'], rank=job['rank'], condition=job['condition'],
            method=method, solved=res['solved'], status=res['status'], plan_len=res['plan_len'],
            len_ratio=(float(res['plan_len']) / max(job['rank'], 1)) if res['plan_len'] is not None else None,
            translator_ms=0.0, search_ms=res['search_ms'], wall_ms=res['wall_ms'],
            true_goal_reached=res['solved'],
        )

    model = job['fd_model']
    res = solve_with_fast_downward(
        model, init_b, goal_b,
        config=job['fd_config'], timeout_s=job['timeout_s'], cache=cache,
    )
    true_ok = False
    if res['solved'] and res['actions'] is not None:
        st = init_b.copy()
        for a in res['actions']:
            st = st ^ proto[a]
        true_ok = bool(np.array_equal(st, goal_b))
    plen = res['plan_len']
    return dict(
        panel=job['panel'], task_id=job['task_id'], rank=job['rank'], condition=job['condition'],
        method=method, solved=res['solved'], status=res['status'], plan_len=plen,
        len_ratio=(float(plen) / max(job['rank'], 1)) if plen is not None else None,
        translator_ms=res['translator_ms'], search_ms=res['search_ms'], wall_ms=res['wall_ms'],
        true_goal_reached=true_ok,
    )


def run_stage1_abstract(csam_m_list: list[str] | None = None, csam_draws: int = 3) -> dict[str, Any]:
    t0 = time.monotonic()
    stage_dir = OUT_DIR / 'stage1_abstract'
    stage_dir.mkdir(parents=True, exist_ok=True)
    proto, inv = load_dictionary()
    oracle = build_oracle_puzzle_model(proto)
    tasks = load_all_221_tasks()

    method_specs = [
        dict(method='ours_gf2'),
        dict(method='greedy_hamming'),
        dict(method='oracle_fd_lama_first_10s', fd_model=oracle, fd_config='lama_first', timeout_s=10.0),
        dict(method='oracle_fd_lama_first_30s', fd_model=oracle, fd_config='lama_first', timeout_s=30.0),
        dict(method='oracle_fd_seq_sat_lama_2011_30s', fd_model=oracle, fd_config='seq_sat_lama_2011', timeout_s=30.0),
        dict(method='oracle_fd_astar_blind_30s', fd_model=oracle, fd_config='astar_blind', timeout_s=30.0),
        dict(method='oracle_fd_astar_hmax_30s', fd_model=oracle, fd_config='astar_hmax', timeout_s=30.0),
    ]

    if csam_m_list is None:
        csam_m_list = ['4', '8', '16', '32', 'all']
    for cname in ('csam_std_k1', 'csam_empty_k1'):
        for m_label in csam_m_list:
            draws = 1 if m_label == 'all' else csam_draws
            for d in range(draws):
                m_path = SAVED_ACTION_MODELS / f'{cname}_m{m_label}_d{d}.pkl.gz'
                if not m_path.is_file():
                    raise FileNotFoundError(f"Missing {m_path}. Run puzzle_model_learning first.")
                model = _load_saved_csam(cname, m_label, d)
                method_specs.append(dict(
                    method=f'{cname}_m{m_label}_d{d}_lama_first',
                    fd_model=model,
                    fd_config='lama_first',
                    timeout_s=10.0,
                ))

    jobs = []
    for spec in method_specs:
        for t in tasks:
            # Skip full 221-task astar_blind / astar_hmax on huge ranks? No, with 30s timeout and 24 workers,
            # let's run fast configs on all 221, and run optimal configs on official (5) + primary (48) + long (48) + sample of new_targets!
            # Actually 221 tasks / 24 workers * 30s worst-case = ~280s (~4.5 min) max even if all timeout!
            jobs.append(dict(prototypes=proto, inverse=inv, **t, **spec))

    PlanCache(OUT_DIR / 'abstract_plan_cache.sqlite')
    rows = []
    with ProcessPoolExecutor(max_workers=20, initializer=_init_abstract_worker) as pool:
        for r in pool.map(_abstract_worker, jobs):
            rows.append(r)

    with gzip.open(stage_dir / 'per_task.csv.gz', 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate by (method, panel)
    agg = []
    seen_methods = [s['method'] for s in method_specs]
    panels = ['official', 'composition_primary', 'composition_long', 'new_targets']
    for method in seen_methods:
        for panel in panels:
            sub = [r for r in rows if r['method'] == method and r['panel'] == panel]
            solved = [r for r in sub if r['solved']]
            true_ok = [r for r in sub if r['true_goal_reached']]
            ratios = [r['len_ratio'] for r in solved if r['len_ratio'] is not None]
            stimes = [r['search_ms'] for r in solved if r['search_ms'] is not None]
            ttimes = [r['translator_ms'] for r in sub if r['translator_ms'] is not None]
            wtimes = [r['wall_ms'] for r in sub if r['wall_ms'] is not None]
            agg.append(dict(
                method=method,
                panel=panel,
                tasks=len(sub),
                solved_rate=len(solved) / len(sub),
                true_goal_rate=len(true_ok) / len(sub),
                mean_plan_len=float(np.mean([r['plan_len'] for r in solved])) if solved else None,
                mean_len_ratio=float(np.mean(ratios)) if ratios else None,
                mean_search_ms=float(np.mean(stimes)) if stimes else None,
                median_search_ms=float(np.median(stimes)) if stimes else None,
                mean_translator_ms=float(np.mean(ttimes)) if ttimes else None,
                mean_wall_ms=float(np.mean(wtimes)) if wtimes else None,
            ))

    with (stage_dir / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)

    summary = dict(complete=True, wall_seconds=time.monotonic() - t0, total_queries=len(rows), rows=agg)
    (stage_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'STAGE1_ABSTRACT_COMPLETE in {summary["wall_seconds"]:.1f}s ({len(rows)} queries)')
    return summary


def run_stage1_official_csam(csam_m_list: list[str] | None = None, csam_draws: int = 3, workers: int = 24) -> dict[str, Any]:
    """Evaluate strict official ICAPS 2024 Conditional-SAM (Alg. 1+2) + FD on all 221 abstract tasks."""
    t0 = time.monotonic()
    stage_dir = OUT_DIR / 'stage1_official_csam'
    stage_dir.mkdir(parents=True, exist_ok=True)
    proto, inv = load_dictionary()
    tasks = load_all_221_tasks()

    if csam_m_list is None:
        csam_m_list = ['8', '16', '25', '32', '64']

    method_specs = []
    for cname in ('csam_official_safe_k1',):
        for m_label in csam_m_list:
            draws = 1 if m_label == 'all' else csam_draws
            for d in range(draws):
                m_path = SAVED_ACTION_MODELS / f'{cname}_m{m_label}_d{d}.pkl.gz'
                if not m_path.is_file():
                    raise FileNotFoundError(f"Missing {m_path}. Run puzzle_model_learning first.")
                model = _load_saved_csam(cname, m_label, d)
                method_specs.append(dict(
                    method=f'{cname}_m{m_label}_d{d}_lama_first',
                    m_label=m_label,
                    draw=d,
                    fd_model=model,
                    fd_config='lama_first',
                    timeout_s=10.0,
                ))

    jobs = [dict(prototypes=proto, inverse=inv, **t, **spec) for spec in method_specs for t in tasks]
    PlanCache(OUT_DIR / 'abstract_plan_cache.sqlite')
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, 24)), initializer=_init_abstract_worker) as pool:
        for r in pool.map(_abstract_worker, jobs):
            rows.append(r)

    # Assert Theorem 3.1 end-to-end inside Fast Downward: 0 unsound solved plans!
    unsound = [r for r in rows if r['solved'] and not r['true_goal_reached']]
    assert not unsound, f'Strict official C-SAM produced {len(unsound)} unsound plans: {unsound[:3]}'

    with gzip.open(stage_dir / 'per_task.csv.gz', 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    panels = ['official', 'composition_primary', 'composition_long', 'new_targets']
    by_draw_rows = []
    for spec in method_specs:
        method = spec['method']
        for panel in panels:
            sub = [r for r in rows if r['method'] == method and r['panel'] == panel]
            solved = [r for r in sub if r['solved']]
            true_ok = [r for r in sub if r['true_goal_reached']]
            ratios = [r['len_ratio'] for r in solved if r['len_ratio'] is not None]
            stimes = [r['search_ms'] for r in solved if r['search_ms'] is not None]
            wtimes = [r['wall_ms'] for r in sub if r['wall_ms'] is not None]
            by_draw_rows.append(dict(
                method=method,
                m=spec['m_label'],
                draw=spec['draw'],
                panel=panel,
                tasks=len(sub),
                solved_rate=len(solved) / len(sub),
                true_goal_rate=len(true_ok) / len(sub),
                unsound_plans=sum(1 for r in solved if not r['true_goal_reached']),
                mean_len_ratio=float(np.mean(ratios)) if ratios else None,
                mean_search_ms=float(np.mean(stimes)) if stimes else None,
                mean_wall_ms=float(np.mean(wtimes)) if wtimes else None,
            ))

    agg_m = []
    for m_label in csam_m_list:
        for panel in panels:
            sub = [r for r in by_draw_rows if r['m'] == m_label and r['panel'] == panel]
            if not sub:
                continue
            sr = [r['solved_rate'] for r in sub]
            tr = [r['true_goal_rate'] for r in sub]
            lr = [r['mean_len_ratio'] for r in sub if r['mean_len_ratio'] is not None]
            agg_m.append(dict(
                method='csam_official_safe_k1_lama_first',
                m=m_label,
                panel=panel,
                draws=len(sub),
                solved_rate_mean=float(np.mean(sr)),
                true_goal_rate_mean=float(np.mean(tr)),
                unsound_plans_total=int(sum(r['unsound_plans'] for r in sub)),
                mean_len_ratio=float(np.mean(lr)) if lr else None,
            ))

    with (stage_dir / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(agg_m[0].keys()))
        w.writeheader()
        w.writerows(agg_m)

    summary = dict(
        complete=True,
        wall_seconds=time.monotonic() - t0,
        total_queries=len(rows),
        unsound_plans_total=0,
        by_m_panel=agg_m,
        by_draw=by_draw_rows,
    )
    (stage_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'STAGE1_OFFICIAL_CSAM_COMPLETE in {summary["wall_seconds"]:.1f}s | queries={len(rows)} | unsound=0')
    for r in agg_m:
        lr_s = f"{r['mean_len_ratio']:.2f}x" if r['mean_len_ratio'] is not None else '—'
        print(f"  m={r['m']:3s} | {r['panel']:20s} | solved={100*r['solved_rate_mean']:6.2f}% | true_goal={100*r['true_goal_rate_mean']:6.2f}% | len_ratio={lr_s} | unsound={r['unsound_plans_total']}")
    return summary


# Worker state for Stage 2 closed-loop MuJoCo evaluation
_STAGE2_CTX: dict[str, Any] = {}


def _init_stage2_worker(replica: int):
    from experiments.puzzle_execution import make_env
    if not _STAGE2_CTX:
        proto, inv = load_dictionary()
        env = make_env('puzzle_4x6', variant=0)
        cache = PlanCache(OUT_DIR / 'closed_loop_plan_cache.sqlite')
        ref_path = COMP_DIR / 'reset_references.json'
        comp_refs = json.loads(ref_path.read_text()) if ref_path.exists() else None
        _STAGE2_CTX.update(proto=proto, inv=inv, env=env, cache=cache, comp_refs=comp_refs)
    actor, rec = load_canonical_actor(replica)
    _STAGE2_CTX['replica'] = replica
    _STAGE2_CTX['actor'] = actor
    _STAGE2_CTX['actor_rec'] = rec


def _completed_shard(summary_file: Path):
    episodes_file = summary_file.with_name('episodes.csv.gz')
    if not summary_file.exists() or not episodes_file.exists():
        return None
    saved = json.loads(summary_file.read_text())
    if not saved.get('complete') or saved.get('errors') != 0:
        return None
    with gzip.open(episodes_file, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    # Old shards could count a driver error as a completed episode with no error.
    if not rows or len(rows) != saved['episodes'] or any(
        row['error'] or row['stop_reason'] == 'planner_inapplicable'
        or row['stop_reason'].startswith('planner_error_rc_') for row in rows
    ):
        return None
    return saved, rows


def _run_shard(job: dict[str, Any]) -> dict[str, Any]:
    from experiments.puzzle_evaluation_config import seed as original_seed, PANELS
    from experiments.composition_data import seed as comp_seed

    method = job['method']
    panel = job['panel']
    replica = job['replica']
    shard_id = job['shard_id']
    tasks = job['tasks']
    planner_spec = job['planner_spec']
    shard_dir = Path(job['shard_dir'])
    shard_dir.mkdir(parents=True, exist_ok=True)
    summary_file = shard_dir / 'summary.json'
    cached = _completed_shard(summary_file)
    if cached is not None:
        saved, rows = cached
        if (all(saved[k] == job[k] for k in ('method', 'panel', 'replica', 'shard_id'))
                and [(int(r['task_id']), int(r['reset'])) for r in rows]
                == [(t['task_id'], i) for t in tasks for i in range(20)]):
            return saved

    if _STAGE2_CTX.get('replica') != replica:
        _init_stage2_worker(replica)

    env = _STAGE2_CTX['env']
    actor = _STAGE2_CTX['actor']
    proto = _STAGE2_CTX['proto']
    inv = _STAGE2_CTX['inv']
    cache = _STAGE2_CTX['cache']
    comp_refs = _STAGE2_CTX['comp_refs'] if panel.startswith('composition_') else None

    started = time.monotonic()
    ep_rows = []
    for t_info in tasks:
        tid = t_info['task_id']
        raw_t = t_info['raw_task']
        init_b = t_info['init_bits']
        goal_b = t_info['goal_bits']

        sops_refs = None
        if panel in ('official', 'new_targets'):
            ref_npz = SOPS_DIR / f'resets/puzzle_4x6/variant_0/{panel}/task_{tid:03d}.npz'
            with np.load(ref_npz) as raw:
                sops_refs = {k: raw[k] for k in raw.files}

        for reset in range(20):
            if panel in ('official', 'new_targets'):
                reset_seed = int(sops_refs['reset_seeds'][reset])
                action_seed = int(sops_refs['action_seeds'][reset])
                cursor = int(np.random.default_rng(
                    original_seed('cursor', 'puzzle_4x6', variant=0, panel=PANELS[panel], task=tid, reset=reset)
                ).integers(24))
            else:
                token = (1000 + 12 * raw_t['rank'] + raw_t['block']) if raw_t['panel'] == 'primary' else (2000 + tid)
                reset_seed = comp_seed(71, 0, token, reset)
                action_seed = comp_seed(72, 0, token, reset)
                cursor = int(np.random.default_rng(comp_seed(75, 0, token, reset)).integers(24))

            env.action_space.seed(action_seed)
            obs, info = env.reset(
                seed=reset_seed,
                options={'task_info': {'init_button_states': init_b.copy(), 'goal_button_states': goal_b.copy()}},
            )
            obs = np.asarray(obs, dtype=np.float32)
            goal = np.asarray(info['goal'], dtype=np.float32)

            if sops_refs is not None:
                np.testing.assert_array_equal(obs, sops_refs['observations'][reset])
                np.testing.assert_array_equal(goal, sops_refs['goals'][reset])
            elif comp_refs is not None:
                ref = comp_refs.get(f'task:{tid}:{reset}')
                if ref is not None:
                    assert np.max(np.abs(obs - np.asarray(ref['observation']))) <= 1e-6
            assert np.array_equal(decode_bits(obs, 24), init_b)
            assert np.array_equal(decode_bits(goal, 24), goal_b)

            executor = PlannerExecutor(
                actor.actions,
                proto,
                goal_b,
                cursor,
                planner_kind=planner_spec['planner_kind'],
                inverse=inv if planner_spec['planner_kind'] == 'ours_gf2' else None,
                fd_model=planner_spec.get('fd_model'),
                fd_config=planner_spec.get('fd_config', 'lama_first'),
                fd_timeout_s=planner_spec.get('fd_timeout_s', 10.0),
                fd_cache=cache if planner_spec['planner_kind'] == 'plan_monitored_fd' else None,
            )

            success = False
            error = ''
            steps = 0
            for _ in range(1000):
                try:
                    action = executor.action(obs)
                    if action is None:
                        if executor.stop_reason is None:
                            raise RuntimeError('Stopped without prior native success or stop_reason')
                        break
                    obs, _, terminated, truncated, info = env.step(action)
                    obs = np.asarray(obs, dtype=np.float32)
                    steps += 1
                    public = np.array_equal(decode_bits(obs, 24), goal_b)
                    success = bool(info.get('success', False))
                    if public != success:
                        raise RuntimeError('Native and public success disagree')
                    if success or terminated or truncated or steps == 1000:
                        executor.action(obs, done=True)
                        break
                except FastDownwardError:
                    raise
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    break

            assert executor.actor_calls + executor.zero_actions == executor.steps
            if not error and executor.stop_reason is None:
                assert executor.steps == steps

            ep_rows.append(dict(
                method=method,
                panel=panel,
                condition=t_info['condition'],
                replica=replica,
                task_id=tid,
                rank=t_info['rank'],
                reset=reset,
                official_success=int(success and not error),
                actions=steps,
                C_H=steps if (success and not error) else 1000,
                actor_calls=executor.actor_calls,
                zero_actions=executor.zero_actions,
                options=len(executor.options),
                planner_queries=executor.planner_queries,
                planner_cache_hits=executor.planner_cache_hits,
                planner_replans=executor.planner_replans,
                planner_failures=executor.planner_failures,
                stop_reason=executor.stop_reason or '',
                error=error,
            ))

    ep_file = shard_dir / 'episodes.csv.gz'
    tmp_ep = shard_dir / 'episodes.csv.gz.tmp'
    with gzip.open(tmp_ep, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)
    tmp_ep.replace(ep_file)

    errors = sum(bool(r['error']) for r in ep_rows)
    summary = dict(
        complete=(errors == 0),
        method=method,
        panel=panel,
        replica=replica,
        shard_id=shard_id,
        episodes=len(ep_rows),
        errors=errors,
        success_rate=float(np.mean([r['official_success'] for r in ep_rows])),
        mean_C_H=float(np.mean([r['C_H'] for r in ep_rows])),
        wall_seconds=time.monotonic() - started,
    )
    tmp_sum = shard_dir / 'summary.json.tmp'
    tmp_sum.write_text(json.dumps(summary, indent=2) + '\n')
    tmp_sum.replace(summary_file)
    if errors:
        raise RuntimeError(f'Shard {method}/{panel}/r{replica}/s{shard_id} had {errors} errors')
    return summary


def run_stage2_closed_loop(
    methods: list[str],
    panels: list[str],
    replicas: list[int],
    workers: int = 24,
    csam_m_std: str = '16',
    csam_m_empty: str = '8',
) -> dict[str, Any]:
    t0 = time.monotonic()
    stage2_dir = OUT_DIR / 'stage2_closed_loop'
    stage2_dir.mkdir(parents=True, exist_ok=True)
    log_path = stage2_dir / 'progress.log'
    PlanCache(OUT_DIR / 'closed_loop_plan_cache.sqlite')

    proto, _ = load_dictionary()
    oracle = build_oracle_puzzle_model(proto)

    spec_map: dict[str, dict[str, Any]] = {
        'ours_gf2': dict(planner_kind='ours_gf2'),
        'greedy_hamming': dict(planner_kind='greedy_hamming'),
        'oracle_fd_lama_first': dict(planner_kind='plan_monitored_fd', fd_model=oracle, fd_config='lama_first', fd_timeout_s=10.0),
        'oracle_fd_seq_sat_lama_2011': dict(planner_kind='plan_monitored_fd', fd_model=oracle, fd_config='seq_sat_lama_2011', fd_timeout_s=30.0),
        'oracle_fd_astar_blind': dict(planner_kind='plan_monitored_fd', fd_model=oracle, fd_config='astar_blind', fd_timeout_s=30.0),
        'oracle_fd_astar_hmax': dict(planner_kind='plan_monitored_fd', fd_model=oracle, fd_config='astar_hmax', fd_timeout_s=30.0),
    }
    for m_name in methods:
        if m_name in spec_map:
            continue
        m_csam = re.fullmatch(r'csam_(std|empty)_k1_m(\w+)_fd', m_name)
        if m_csam:
            kind_name = f'csam_{m_csam.group(1)}_k1'
            m_label = m_csam.group(2)
            spec_map[m_name] = dict(
                planner_kind='plan_monitored_fd',
                fd_model=_load_saved_csam(kind_name, m_label, 0),
                fd_config='lama_first',
                fd_timeout_s=10.0,
            )

    all_tasks = load_all_221_tasks()
    tasks_by_panel = {p: [t for t in all_tasks if t['panel'] == p] for p in ('official', 'composition_primary', 'composition_long', 'new_targets')}

    jobs = []
    for method in methods:
        pspec = spec_map[method]
        for panel in panels:
            ptasks = tasks_by_panel[panel]
            # Shard into small chunks (e.g. 5-10 tasks per shard) so 24 workers stay well balanced
            chunk = 5 if panel == 'official' else 8
            for replica in replicas:
                for s_idx in range(0, len(ptasks), chunk):
                    sub_tasks = ptasks[s_idx:s_idx + chunk]
                    shard_id = s_idx // chunk
                    jobs.append(dict(
                        method=method,
                        panel=panel,
                        replica=replica,
                        shard_id=shard_id,
                        tasks=sub_tasks,
                        planner_spec=pspec,
                        shard_dir=str(stage2_dir / 'shards' / method / panel / f'replica_{replica}' / f'shard_{shard_id:02d}'),
                    ))

    # Reuse each worker's loaded actor across shards.
    jobs.sort(key=lambda j: (j['replica'], j['method'], j['panel'], j['shard_id']))

    done_count = 0
    total_jobs = len(jobs)
    with log_path.open('a') as lf:
        lf.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] START methods={methods} panels={panels} replicas={replicas} shards={total_jobs}\n')
        lf.flush()

    with ProcessPoolExecutor(max_workers=min(workers, 24)) as pool:
        for res in pool.map(_run_shard, jobs):
            done_count += 1
            if done_count % 8 == 0 or done_count == total_jobs:
                msg = (
                    f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {done_count}/{total_jobs} '
                    f'{res["method"]}/{res["panel"]}/r{res["replica"]}/s{res["shard_id"]} '
                    f'S={100*res["success_rate"]:.2f}% C_H={res["mean_C_H"]:.1f} ({res["wall_seconds"]:.1f}s)\n'
                )
                with log_path.open('a') as lf:
                    lf.write(msg)
                print(msg, end='', flush=True)

    # An explicitly selected subset of replicas can be run incrementally.
    return aggregate_stage2(stage2_dir, wall_seconds=time.monotonic() - t0, require_full_cohort=False)


def aggregate_stage2(
    stage2_dir: Path, wall_seconds: float = 0.0, *, require_full_cohort: bool = True
) -> dict[str, Any]:
    all_rows = []
    for shard in sorted((stage2_dir / 'shards').rglob('shard_*')):
        cached = _completed_shard(shard / 'summary.json')
        if cached is None:
            raise RuntimeError(f'Incomplete or invalid shard: {shard}')
        saved, rows = cached
        if any((r['method'], r['panel'], int(r['replica'])) !=
               (saved['method'], saved['panel'], saved['replica']) for r in rows):
            raise RuntimeError(f'Mismatched shard identity: {shard}')
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError(f'No closed-loop shards found under {stage2_dir / "shards"}')

    # Group by (method, panel, condition) -> per-model means across 8 models
    groups: dict[tuple[str, str, str], dict[int, list[dict[str, Any]]]] = {}
    rank_groups: dict[tuple[str, str, int], dict[int, list[dict[str, Any]]]] = {}
    for r in all_rows:
        rep = int(r['replica'])
        groups.setdefault((r['method'], r['panel'], 'ALL'), {}).setdefault(rep, []).append(r)
        if r['condition'] != r['panel']:
            groups.setdefault((r['method'], r['panel'], r['condition']), {}).setdefault(rep, []).append(r)
        rank_groups.setdefault((r['method'], r['panel'], int(r['rank'])), {}).setdefault(rep, []).append(r)

    # A missing directory is invisible to rglob. Check the episode keys against
    # the task definitions before opening any existing output for writing.
    required = {}
    for task in load_all_221_tasks():
        required.setdefault(task['panel'], set()).update(
            (task['task_id'], task['condition'], task['rank'], reset) for reset in range(20)
        )
    for (method, panel, cond), rep_map in groups.items():
        if cond != 'ALL':
            continue
        if require_full_cohort and set(rep_map) != set(range(8)):
            raise RuntimeError(f'Incomplete replica cohort: {method}/{panel}')
        for rep, rows in rep_map.items():
            keys = {(int(r['task_id']), r['condition'], int(r['rank']), int(r['reset'])) for r in rows}
            if len(keys) != len(rows) or keys != required.get(panel):
                raise RuntimeError(f'Incomplete or duplicate episodes: {method}/{panel}/replica_{rep}')

    summary_rows = []
    for (method, panel, cond), rep_map in sorted(groups.items()):
        reps = sorted(rep_map.keys())
        s_vals = [float(np.mean([int(x['official_success']) for x in rep_map[rep]])) for rep in reps]
        c_vals = [float(np.mean([float(x['C_H']) for x in rep_map[rep]])) / 1000.0 for rep in reps]
        pq_vals = [float(np.mean([int(x['planner_queries']) for x in rep_map[rep]])) for rep in reps]
        pf_vals = [float(np.mean([int(x['planner_failures']) > 0 for x in rep_map[rep]])) for rep in reps]
        n_eps = sum(len(v) for v in rep_map.values())
        summary_rows.append(dict(
            method=method,
            panel=panel,
            condition=cond,
            models=len(reps),
            episodes=n_eps,
            success_mean_pct=100.0 * float(np.mean(s_vals)),
            success_sd_pct=100.0 * (float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0),
            cost_norm_mean=float(np.mean(c_vals)),
            cost_norm_sd=float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0,
            mean_planner_queries=float(np.mean(pq_vals)),
            planner_failure_ep_rate=float(np.mean(pf_vals)),
        ))

    rank_rows = []
    for (method, panel, rank), rep_map in sorted(rank_groups.items()):
        reps = sorted(rep_map.keys())
        s_vals = [float(np.mean([int(x['official_success']) for x in rep_map[rep]])) for rep in reps]
        c_vals = [float(np.mean([float(x['C_H']) for x in rep_map[rep]])) / 1000.0 for rep in reps]
        rank_rows.append(dict(
            method=method,
            panel=panel,
            rank=rank,
            models=len(reps),
            episodes=sum(len(v) for v in rep_map.values()),
            success_mean_pct=100.0 * float(np.mean(s_vals)),
            success_sd_pct=100.0 * (float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0),
            cost_norm_mean=float(np.mean(c_vals)),
            cost_norm_sd=float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0,
        ))

    summary_file = stage2_dir / 'summary.csv'
    if summary_file.exists():
        with summary_file.open(newline='') as f:
            for row in csv.DictReader(f):
                key = row['method'], row['panel'], row['condition']
                if len(groups.get(key, {})) < int(row['models']):
                    raise RuntimeError(f'Refusing to replace a more complete summary: {key}')
    with summary_file.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (stage2_dir / 'by_rank.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
        w.writeheader()
        w.writerows(rank_rows)

    out = dict(complete=True, wall_seconds=wall_seconds, summary=summary_rows, by_rank=rank_rows)
    (stage2_dir / 'summary.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    s1 = sub.add_parser('stage1')
    s1.add_argument('--csam-m', nargs='*', default=['4', '8', '16', '32', 'all'])
    s1.add_argument('--csam-draws', type=int, default=3)

    s1o = sub.add_parser('stage1-official-csam')
    s1o.add_argument('--csam-m', nargs='*', default=['8', '16', '25', '32', '64'])
    s1o.add_argument('--csam-draws', type=int, default=3)
    s1o.add_argument('--workers', type=int, default=24)

    s2 = sub.add_parser('stage2')
    s2.add_argument('--methods', nargs='+', required=True)
    s2.add_argument('--panels', nargs='+', default=['official'])
    s2.add_argument('--replicas', nargs='+', type=int, default=list(range(8)))
    s2.add_argument('--workers', type=int, default=24)
    s2.add_argument('--csam-m-std', default='16')
    s2.add_argument('--csam-m-empty', default='8')

    sub.add_parser('aggregate')

    args = p.parse_args()
    if args.cmd == 'stage1':
        run_stage1_abstract(csam_m_list=args.csam_m, csam_draws=args.csam_draws)
    elif args.cmd == 'stage1-official-csam':
        run_stage1_official_csam(csam_m_list=args.csam_m, csam_draws=args.csam_draws, workers=args.workers)
    elif args.cmd == 'stage2':
        run_stage2_closed_loop(
            methods=args.methods,
            panels=args.panels,
            replicas=args.replicas,
            workers=args.workers,
            csam_m_std=args.csam_m_std,
            csam_m_empty=args.csam_m_empty,
        )
    elif args.cmd == 'aggregate':
        res = aggregate_stage2(OUT_DIR / 'stage2_closed_loop')
        print(json.dumps(res['summary'], indent=2))


if __name__ == '__main__':
    main()
