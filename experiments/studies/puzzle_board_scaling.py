#!/usr/bin/env python3
"""Appendix D.1 (board scaling): Abstract planning scalability from 4x5 (n=20) to 8x8 (n=64) LightsOut boards.

Compares GF(2) / RREF exact solver (Ours) vs. official Fast Downward
(lama_first and astar_blind, 30s time limit) across 20 reachable goals per board.
"""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies.action_models import build_oracle_puzzle_model, gf2_rank
from experiments.studies.fd_planner import PlanCache, solve_with_fast_downward

OUT_DIR = ROOT / 'results/studies/board_scaling'
BOARDS: list[tuple[str, int, int]] = [
    ('4x5', 4, 5),
    ('4x6', 4, 6),
    ('5x6', 5, 6),
    ('6x6', 6, 6),
    ('8x8', 8, 8),
]
GOALS_PER_BOARD = 20
TIMEOUT_S = 30.0


def build_lightsout_matrix(rows: int, cols: int) -> np.ndarray:
    """Standard orthogonal-neighbor LightsOut matrix E (rows*cols, rows*cols) with prototypes as rows."""
    n = rows * cols
    proto = np.zeros((n, n), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            j = r * cols + c
            for dr, dc in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    proto[j, nr * cols + nc] = 1
    return proto


def gf2_rref_solve_min_weight(E_cols: np.ndarray, target_delta: np.ndarray) -> tuple[bool, np.ndarray | None, int]:
    """Solve (E_cols @ x) & 1 == target_delta over GF(2), returning min-weight solution if nullity <= 12."""
    n, m = E_cols.shape
    aug = np.hstack([E_cols.copy() & 1, target_delta[:, None] & 1])
    pivots = []
    r = 0
    for c in range(m):
        if r >= n:
            break
        ones = np.flatnonzero(aug[r:, c])
        if len(ones) == 0:
            continue
        p = r + int(ones[0])
        if p != r:
            aug[[r, p]] = aug[[p, r]]
        for rr in np.flatnonzero(aug[:, c]):
            if rr != r:
                aug[rr] ^= aug[r]
        pivots.append((r, c))
        r += 1
    # Check consistency
    if np.any(aug[r:, -1]):
        return False, None, m - len(pivots)
    x0 = np.zeros(m, dtype=np.uint8)
    for row_i, col_i in pivots:
        x0[col_i] = aug[row_i, -1]
    free_cols = [c for c in range(m) if all(c != pc for _, pc in pivots)]
    if not free_cols:
        return True, x0, 0
    # Nullspace basis
    basis = []
    for fc in free_cols:
        v = np.zeros(m, dtype=np.uint8)
        v[fc] = 1
        for row_i, col_i in pivots:
            if aug[row_i, fc]:
                v[col_i] = 1
        basis.append(v)
    if len(basis) <= 12:
        best_x = x0
        best_w = int(x0.sum())
        for mask in range(1, 1 << len(basis)):
            cand = x0.copy()
            for bi in range(len(basis)):
                if (mask >> bi) & 1:
                    cand ^= basis[bi]
            w = int(cand.sum())
            if w < best_w:
                best_w = w
                best_x = cand
        return True, best_x, len(basis)
    return True, x0, len(basis)


_SCALING_CACHE: PlanCache | None = None


def _init_scaling_worker():
    global _SCALING_CACHE
    _SCALING_CACHE = PlanCache(OUT_DIR / 'plan_cache.sqlite')


def _solve_worker(job: dict[str, Any]) -> dict[str, Any]:
    proto = job['prototypes']
    init_b = job['init_bits']
    goal_b = job['goal_bits']
    config = job['config']
    model = build_oracle_puzzle_model(proto)
    cache = _SCALING_CACHE or PlanCache(OUT_DIR / 'plan_cache.sqlite')
    if config == 'ours_gf2':
        t0 = time.perf_counter()
        ok, x_sol, nullity = gf2_rref_solve_min_weight(proto.T, init_b ^ goal_b)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert ok and x_sol is not None
        return dict(
            board=job['board'], n=job['n'], rank=job['rank'], nullity=nullity,
            goal_idx=job['goal_idx'], opt_len=job['opt_len'], config=config,
            solved=True, status='solved', plan_len=int(x_sol.sum()),
            len_ratio=float(x_sol.sum()) / max(job['opt_len'], 1),
            translator_ms=0.0, search_ms=dt_ms, wall_ms=dt_ms,
        )
    res = solve_with_fast_downward(model, init_b, goal_b, config=config, timeout_s=TIMEOUT_S, cache=cache)
    plen = res['plan_len']
    return dict(
        board=job['board'], n=job['n'], rank=job['rank'], nullity=job['nullity'],
        goal_idx=job['goal_idx'], opt_len=job['opt_len'], config=config,
        solved=res['solved'], status=res['status'], plan_len=plen,
        len_ratio=(float(plen) / max(job['opt_len'], 1)) if plen is not None else None,
        translator_ms=res['translator_ms'], search_ms=res['search_ms'], wall_ms=res['wall_ms'],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--boards',
        nargs='+',
        default=[name for name, _, _ in BOARDS],
        choices=[name for name, _, _ in BOARDS],
        help='Lights Out board sizes to benchmark.',
    )
    p.add_argument('--goals', type=int, default=GOALS_PER_BOARD, help='Random goals per board.')
    p.add_argument('--workers', type=int, default=20, help='Parallel solver workers.')
    args = p.parse_args()

    selected = [(name, r, c) for name, r, c in BOARDS if name in args.boards]
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    board_meta = []

    for b_idx, (name, rows, cols) in enumerate(BOARDS):
        if name not in args.boards:
            continue
        proto = build_lightsout_matrix(rows, cols)
        n = rows * cols
        rank = gf2_rank(proto)
        nullity = n - rank
        board_meta.append(dict(board=name, rows=rows, cols=cols, n=n, rank=rank, nullity=nullity))

        rng = np.random.default_rng(np.random.SeedSequence([20261121, 103, b_idx]))
        for g_idx in range(args.goals):
            init_b = np.zeros(n, dtype=np.uint8)
            # Sample half of the goals around n//2 effects, half random nonzero combinations
            if g_idx < args.goals // 2:
                k_req = max(2, n // 2)
                chosen = rng.choice(n, size=k_req, replace=False)
                x_raw = np.zeros(n, dtype=np.uint8)
                x_raw[chosen] = 1
            else:
                x_raw = rng.integers(0, 2, size=n, dtype=np.uint8)
                if not np.any(x_raw):
                    x_raw[0] = 1
            goal_b = (proto.T @ x_raw) & 1
            ok, x_opt, _ = gf2_rref_solve_min_weight(proto.T, init_b ^ goal_b)
            assert ok and x_opt is not None
            opt_len = int(x_opt.sum())
            if opt_len == 0:
                x_raw[0] ^= 1
                goal_b = (proto.T @ x_raw) & 1
                ok, x_opt, _ = gf2_rref_solve_min_weight(proto.T, init_b ^ goal_b)
                opt_len = int(x_opt.sum())

            for cfg in ('ours_gf2', 'lama_first', 'astar_blind'):
                jobs.append(dict(
                    board=name, n=n, rank=rank, nullity=nullity,
                    prototypes=proto, init_bits=init_b, goal_bits=goal_b,
                    goal_idx=g_idx, opt_len=opt_len, config=cfg,
                ))

    PlanCache(OUT_DIR / 'plan_cache.sqlite')
    results = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 24)), initializer=_init_scaling_worker) as pool:
        for res in pool.map(_solve_worker, jobs):
            results.append(res)

    # Save per-query CSV
    with (OUT_DIR / 'per_goal.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    summary_rows = []
    for name, _, _ in selected:
        for cfg in ('ours_gf2', 'lama_first', 'astar_blind'):
            sub = [r for r in results if r['board'] == name and r['config'] == cfg]
            solved = [r for r in sub if r['solved']]
            ratios = [r['len_ratio'] for r in solved if r['len_ratio'] is not None]
            stimes = [r['search_ms'] for r in solved if r['search_ms'] is not None]
            ttimes = [r['translator_ms'] for r in solved if r['translator_ms'] is not None]
            wtimes = [r['wall_ms'] for r in sub if r['wall_ms'] is not None]
            summary_rows.append(dict(
                board=name,
                n=sub[0]['n'],
                rank=sub[0]['rank'],
                nullity=sub[0]['nullity'],
                config=cfg,
                goals=len(sub),
                solved=len(solved),
                solve_rate=len(solved) / len(sub),
                mean_opt_len=float(np.mean([r['opt_len'] for r in sub])),
                mean_plan_len=float(np.mean([r['plan_len'] for r in solved])) if solved else None,
                mean_len_ratio=float(np.mean(ratios)) if ratios else None,
                mean_search_ms=float(np.mean(stimes)) if stimes else None,
                median_search_ms=float(np.median(stimes)) if stimes else None,
                mean_translator_ms=float(np.mean(ttimes)) if ttimes else None,
                mean_wall_ms=float(np.mean(wtimes)) if wtimes else None,
            ))

    with (OUT_DIR / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary = dict(
        complete=True,
        timeout_s=TIMEOUT_S,
        goals_per_board=args.goals,
        boards=board_meta,
        wall_seconds=time.monotonic() - t0,
        rows=summary_rows,
    )
    (OUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    print(f'BOARD_SCALING_COMPLETE in {summary["wall_seconds"]:.1f}s')
    print('Board | n  | Config      | Solved | SolveRate | LenRatio | Search_ms | Trans_ms')
    for r in summary_rows:
        lr = f"{r['mean_len_ratio']:.2f}x" if r['mean_len_ratio'] is not None else '  -- '
        sm = f"{r['mean_search_ms']:9.3f}" if r['mean_search_ms'] is not None else '       --'
        tm = f"{r['mean_translator_ms']:8.1f}" if r['mean_translator_ms'] is not None else '      --'
        print(f"{r['board']:5s} | {r['n']:2d} | {r['config']:11s} | {r['solved']:2d}/{r['goals']:2d}  | {100*r['solve_rate']:8.1f}% | {lr:8s} | {sm} | {tm}")


if __name__ == '__main__':
    main()
