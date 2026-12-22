#!/usr/bin/env python3
"""Compare Scene preconditions and placement scores in closed-loop evaluation.

All conditions reuse the eight Scene actors (seeds 31501-31508) and the same
evaluation resets (46000-46019).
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
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.scene_config import CFG, fold_is_validation, path as formal_path
from experiments.scene_data import (
    EXEC,
    MASK,
    NAMES,
    SEM,
    closing_targets,
    goal_hit,
    inside,
    observation_features,
    request_target,
    seed as scene_seed,
    training_directory,
)
from experiments.scene_events import semantics
from experiments.scene_planner import full_plan
from experiments.studies.shard_utils import read_episode_grid

BASE_FORMAL = formal_path('output')
BASE_EXAMPLES = ROOT / 'examples/scene'
BASE_RESETS = BASE_EXAMPLES / 'resets'
PUBLIC_DATA = formal_path('public_data')
OUT_DIR = ROOT / 'results/studies/scene_preconditions'

PROPOSITIONS = ('b0', 'b1', 'dopen', 'wopen', 'inside')
LITERALS = tuple(
    lit for p in PROPOSITIONS for lit in (f'{p}=1', f'{p}=0')
)

DEFAULT_WEIGHTS = (1.0, 40.0, 10.0)

CONDITIONS: list[dict[str, Any]] = [
    {'name': 'ours_supplied', 'mode': 'supplied', 'weights': (1.0, 40.0, 10.0), 'description': 'Paper Scene planner (correction v2)'},
    {'name': 'ours_sam_preconditions', 'mode': 'sam_preconditions', 'weights': (1.0, 40.0, 10.0), 'description': 'SAM-learned preconditions from 900 train trajs'},
    {'name': 'ours_precondition_free', 'mode': 'precondition_free', 'weights': (1.0, 40.0, 10.0), 'description': 'All b0/b1/dopen precondition guards removed'},
    {'name': 'weights_1_1_1', 'mode': 'supplied', 'weights': (1.0, 1.0, 1.0), 'description': 'Uniform placement score weights (1,1,1)'},
    {'name': 'weights_0_40_10', 'mode': 'supplied', 'weights': (0.0, 40.0, 10.0), 'description': 'No support-count weight (0,40,10)'},
    {'name': 'weights_1_10_40', 'mode': 'supplied', 'weights': (1.0, 10.0, 40.0), 'description': 'Swapped error weights (1,10,40)'},
    {'name': 'weights_0_0_0', 'mode': 'supplied', 'weights': (0.0, 0.0, 0.0), 'description': 'Pure feasibility selection (0,0,0)'},
]


def atomic_write_json(dest: Path, obj: Any) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'{dest.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, dest)


def atomic_write_csv_gz(dest: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'{dest.name}.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, dest)


def propositions_from_sem(sem: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the 5 discrete boolean propositions from public 7D semantics."""
    s = np.asarray(sem)
    return {
        'b0': (s[..., 3] > 0.5),
        'b1': (s[..., 4] > 0.5),
        'dopen': (s[..., 5] < SEM['drawer_open_threshold']),
        'wopen': (s[..., 6] > SEM['window_open_threshold']),
        'inside': inside(s).astype(bool),
    }


def _sam_intersection(sem_subset: np.ndarray) -> dict[str, Any]:
    n = int(len(sem_subset))
    if n == 0:
        return {
            'count': 0,
            'learned_literals': [],
            'literal_counts': {},
            'literal_rates': {},
        }
    props = propositions_from_sem(sem_subset)
    counts: dict[str, int] = {}
    rates: dict[str, float] = {}
    learned: list[str] = []
    for p in PROPOSITIONS:
        arr = np.asarray(props[p], dtype=bool)
        c1 = int(arr.sum())
        c0 = int(n - c1)
        counts[f'{p}=1'] = c1
        counts[f'{p}=0'] = c0
        rates[f'{p}=1'] = float(c1 / n)
        rates[f'{p}=0'] = float(c0 / n)
        if c1 == n:
            learned.append(f'{p}=1')
        elif c0 == n:
            learned.append(f'{p}=0')
    return {
        'count': n,
        'learned_literals': learned,
        'literal_counts': counts,
        'literal_rates': rates,
    }


def run_sam_analysis(force: bool = False) -> dict[str, Any]:
    """Run offline propositional SAM + contact-bump & N-SAM slope audit on the 900 training trajectories."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / 'sam_analysis.json'
    if out_file.exists() and not force:
        return json.loads(out_file.read_text())

    with np.load(PUBLIC_DATA) as z:
        sem = np.asarray(z['semantics'], dtype=np.float64)
        segments = np.asarray(z['segments'], dtype=np.int64)  # [start, end, k, ep, onset_a, offset_b]
    with np.load(BASE_FORMAL / 'data/macros.npz') as z:
        macros = np.asarray(z['macros'], dtype=np.int64)  # [start, end, k, target, ep, subtype]

    train_macros = macros[~fold_is_validation(macros[:, 4])]
    train_segs = segments[~fold_is_validation(segments[:, 3])]
    assert len(train_macros) == 15062, f'Expected 15062 train macros, got {len(train_macros)}'

    starts_m = train_macros[:, 0]
    ends_m = train_macros[:, 1]
    skills_m = train_macros[:, 2]
    subtypes_m = train_macros[:, 5]

    in_start_m = inside(sem[starts_m]).astype(bool)
    in_end_m = inside(sem[ends_m]).astype(bool)
    dopen_start_m = (sem[starts_m, 5] < SEM['drawer_open_threshold'])

    groups_macro = {
        'button0': starts_m[skills_m == 0],
        'button1': starts_m[skills_m == 1],
        'drawer': starts_m[skills_m == 2],
        'window': starts_m[skills_m == 3],
        'cube_all': starts_m[skills_m == 4],
        'cube_into_drawer_subtype5': starts_m[(skills_m == 4) & (subtypes_m == 5)],
        'cube_table_subtype4': starts_m[(skills_m == 4) & (subtypes_m == 4)],
        'cube_on_table_clean': starts_m[(skills_m == 4) & (~in_start_m) & (~in_end_m)],
        'cube_out_of_drawer_strict': starts_m[(skills_m == 4) & in_start_m & dopen_start_m & (~in_end_m)],
    }
    macro_results = {name: _sam_intersection(sem[idx]) for name, idx in groups_macro.items()}

    # Also check at strict physical motion onset (onset_a from segments[:, 4])
    onsets_s = train_segs[:, 4]
    ends_s = train_segs[:, 1]
    skills_s = train_segs[:, 2]
    in_onset_s = inside(sem[onsets_s]).astype(bool)
    in_end_s = inside(sem[ends_s]).astype(bool)
    dopen_onset_s = (sem[onsets_s, 5] < SEM['drawer_open_threshold'])

    groups_onset = {
        'button0': onsets_s[skills_s == 0],
        'button1': onsets_s[skills_s == 1],
        'drawer': onsets_s[skills_s == 2],
        'window': onsets_s[skills_s == 3],
        'cube_into_drawer': onsets_s[(skills_s == 4) & (~in_onset_s) & in_end_s],
        'cube_on_table': onsets_s[(skills_s == 4) & (~in_onset_s) & (~in_end_s)],
        'cube_out_of_drawer_strict': onsets_s[(skills_s == 4) & in_onset_s & dopen_onset_s & (~in_end_s)],
    }
    onset_results = {name: _sam_intersection(sem[idx]) for name, idx in groups_onset.items()}

    # Contact-bump noise quantification during drawer motion when inside == 0
    dseg = train_segs[skills_s == 2]
    dseg_in0 = inside(sem[dseg[:, 4]]).astype(bool)
    disp_strict = np.linalg.norm(sem[dseg[:, 5], :3] - sem[dseg[:, 4], :3], axis=-1)
    disp_seg_macro = np.linalg.norm(sem[dseg[:, 1], :3] - sem[dseg[:, 0], :3], axis=-1)

    dmac = train_macros[skills_m == 2]
    dmac_in0 = inside(sem[dmac[:, 0]]).astype(bool)
    disp_mac = np.linalg.norm(sem[dmac[:, 1], :3] - sem[dmac[:, 0], :3], axis=-1)

    # N-SAM linear transport regression vs robust median slope
    # On step transitions (ep % 10 != 0) where |dq| > 0.001
    with np.load(formal_path('raw_dataset')) as raw:
        term = np.asarray(raw['terminals'], dtype=bool)
    ends_raw = np.flatnonzero(term)
    ep_id = np.cumsum(np.r_[0, term[:-1]]).astype(np.int64)
    valid_step = (~term) & (~fold_is_validation(ep_id))
    # Safe slicing per step transition t -> t+1 within episode
    t_idx = np.flatnonzero(valid_step)
    dq = sem[t_idx + 1, 5] - sem[t_idx, 5]
    dc = sem[t_idx + 1, :3] - sem[t_idx, :3]
    in_step = inside(sem[t_idx]).astype(bool)

    moving_dq = np.abs(dq) > 0.001
    pooled_mask = moving_dq & (np.linalg.norm(dc, axis=1) > 0.001)
    inside_mask = moving_dq & in_step & (np.linalg.norm(dc, axis=1) > 0.001)
    all_drawer_mov = moving_dq  # includes both inside=0 (dc~0) and inside=1

    ratios_pooled = dc[pooled_mask] / dq[pooled_mask, None]
    ratios_inside = dc[inside_mask] / dq[inside_mask, None]
    ratios_all_mov = dc[all_drawer_mov] / dq[all_drawer_mov, None]

    ols_inside_beta, _, _, _ = np.linalg.lstsq(dq[inside_mask, None], dc[inside_mask], rcond=None)
    ols_all_beta, _, _, _ = np.linalg.lstsq(dq[all_drawer_mov, None], dc[all_drawer_mov], rcond=None)

    pred_in_median = dq[inside_mask, None] * np.median(ratios_pooled, axis=0)
    pred_in_ols_all = dq[inside_mask, None] * ols_all_beta[0]
    rmse_median_mm = np.sqrt(np.mean((dc[inside_mask] - pred_in_median) ** 2, axis=0)) * 1000.0
    rmse_ols_all_mm = np.sqrt(np.mean((dc[inside_mask] - pred_in_ols_all) ** 2, axis=0)) * 1000.0

    # Derive canonical planner preconditions directly from macro SAM results
    learned_pre = {
        'button0': sorted(macro_results['button0']['learned_literals']),
        'button1': sorted(macro_results['button1']['learned_literals']),
        'drawer': sorted(macro_results['drawer']['learned_literals']),
        'window': sorted(macro_results['window']['learned_literals']),
        'cube_into_drawer': sorted(macro_results['cube_into_drawer_subtype5']['learned_literals']),
        'cube_on_table': sorted(macro_results['cube_on_table_clean']['learned_literals']),
        'cube_out_of_drawer_count': int(macro_results['cube_out_of_drawer_strict']['count']),
    }

    report = {
        'train_episodes': 900,
        'train_macros': int(len(train_macros)),
        'train_segments': int(len(train_segs)),
        'macro_start_sam': macro_results,
        'strict_onset_sam': onset_results,
        'learned_preconditions': learned_pre,
        'contact_bump_noise': {
            'strict_segment_inside0_n': int((~dseg_in0).sum()),
            'strict_segment_bump_gt_2cm_count': int((disp_strict[~dseg_in0] > 0.02).sum()),
            'strict_segment_bump_gt_2cm_rate': float((disp_strict[~dseg_in0] > 0.02).mean()),
            'segment_macro_bump_gt_2cm_rate': float((disp_seg_macro[~dseg_in0] > 0.02).mean()),
            'formal_macro_inside0_n': int((~dmac_in0).sum()),
            'formal_macro_bump_gt_2cm_count': int((disp_mac[~dmac_in0] > 0.02).sum()),
            'formal_macro_bump_gt_2cm_rate': float((disp_mac[~dmac_in0] > 0.02).mean()),
            'formal_macro_inside1_n': int(dmac_in0.sum()),
        },
        'transport_regression_audit': {
            'co_moving_steps_pooled': int(pooled_mask.sum()),
            'co_moving_steps_inside': int(inside_mask.sum()),
            'all_drawer_moving_steps': int(all_drawer_mov.sum()),
            'median_slope_pooled': np.median(ratios_pooled, axis=0).tolist(),
            'median_slope_inside': np.median(ratios_inside, axis=0).tolist(),
            'ols_slope_inside_only': ols_inside_beta[0].tolist(),
            'ols_slope_all_drawer_moving': ols_all_beta[0].tolist(),
            'inside_rmse_mm_using_pooled_median': rmse_median_mm.tolist(),
            'inside_rmse_mm_using_all_ols': rmse_ols_all_mm.tolist(),
        },
    }
    atomic_write_json(out_file, report)
    return report


def _check_literals(state_dict: dict[str, int], req_literals: list[str]) -> bool:
    for lit in req_literals:
        name, val_s = lit.split('=')
        if state_dict[name] != int(val_s):
            return False
    return True


def plan_scene(
    s: np.ndarray,
    g: np.ndarray,
    support: dict[str, Any],
    *,
    mode: str = 'supplied',
    learned_pre: dict[str, Any] | None = None,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> dict[str, Any] | None:
    """Parameterized Scene planner supporting supplied, SAM-learned, precondition-free, and weight-swept modes."""
    positions = s.copy()
    positions[3:5] = g[3:5]
    if goal_hit(positions, g):
        return full_plan(s, g, support)

    beta = np.asarray(support['beta'], dtype=np.float64)
    is_inside = bool(inside(s))
    target_inside = bool(inside(g))
    values, valid = closing_targets(s, g, beta)
    qclose = float(values[0]) if valid[0] else None
    cube_ok = bool(np.linalg.norm(s[:3] - g[:3]) < SEM['cube_goal_check'])
    composed = (qclose is not None) if (is_inside and target_inside) else cube_ok

    dgoal = int(g[5] < SEM['drawer_open_threshold'])
    wgoal = int(g[6] > SEM['window_open_threshold'])
    d = int(s[5] < SEM['drawer_open_threshold'])
    w = int(s[6] > SEM['window_open_threshold'])
    desired_drawer = qclose if qclose is not None else float(g[5])

    if mode == 'sam_preconditions':
        assert learned_pre is not None
        drawer_req = list(learned_pre['drawer'])
        window_req = list(learned_pre['window'])
        cube_in_req = list(learned_pre['cube_into_drawer'])
        cube_table_req = list(learned_pre['cube_on_table'])
    else:
        drawer_req = ['b0=1'] if mode == 'supplied' else []
        window_req = ['b1=1'] if mode == 'supplied' else []
        cube_in_req = ['dopen=1', 'b0=1'] if mode == 'supplied' else []
        cube_table_req = []

    cur_props = {'b0': int(s[3] > 0.5), 'b1': int(s[4] > 0.5), 'dopen': d, 'wopen': w, 'inside': int(is_inside)}

    start_discrete = (int(s[3]), int(s[4]), d, w, int(composed))
    goal_discrete = (int(g[3]), int(g[4]), dgoal, wgoal, 1)

    # Continuous position corrections precede the final button settings.
    if (d, w, int(composed)) == (dgoal, wgoal, 1):
        if is_inside and target_inside and not cube_ok and qclose is not None:
            if not _check_literals(cur_props, drawer_req) and mode != 'precondition_free':
                return dict(skill=0, target=1.0)
            return dict(skill=2, target=qclose)
        for k, req_lits, col, target in [
            (2, drawer_req, 5, desired_drawer),
            (3, window_req, 6, float(g[6])),
        ]:
            if abs(s[col] - target) > SEM['mechanism_goal_check']:
                if mode != 'precondition_free' and not _check_literals(cur_props, req_lits):
                    return dict(skill=k - 2, target=1.0)
                return dict(skill=k, target=target)
        if not cube_ok and not (is_inside and qclose is not None):
            if mode == 'sam_preconditions':
                # Enforce SAM preconditions for cube table placement too
                if not target_inside and not _check_literals(cur_props, cube_table_req):
                    return None
                if target_inside and not _check_literals(cur_props, cube_in_req):
                    # Need BFS to satisfy preconditions first (cannot reach here when composed==1 unless cube_ok)
                    pass
                else:
                    return dict(skill=4, target=g[:3].copy())
            else:
                return dict(skill=4, target=g[:3].copy())
        if start_discrete == goal_discrete:
            return None

    # Symbolic BFS search
    if mode == 'sam_preconditions':
        # Include abstract `ins` bit to model `{dopen=1, inside=0}` vs `cube_out_of_drawer` conservatism
        start = (int(s[3]), int(s[4]), d, w, int(composed), int(is_inside))
        goal_b0, goal_b1 = int(g[3]), int(g[4])

        def is_goal(v):
            return v[:5] == (goal_b0, goal_b1, dgoal, wgoal, 1)

        def successors_sam(v):
            b0, b1, dd, ww, c, ins = v
            st = {'b0': b0, 'b1': b1, 'dopen': dd, 'wopen': ww, 'inside': ins}
            if _check_literals(st, learned_pre['button0']):
                yield (1 - b0, b1, dd, ww, c, ins), (0, float(1 - b0))
            if _check_literals(st, learned_pre['button1']):
                yield (b0, 1 - b1, dd, ww, c, ins), (1, float(1 - b1))
            if _check_literals(st, drawer_req):
                yield (b0, b1, 1 - dd, ww, c, ins), (2, float(support['drawer_open']) if not dd else desired_drawer)
            if _check_literals(st, window_req):
                yield (b0, b1, dd, 1 - ww, c, ins), (3, SEM['window_endpoints'][1 - ww])
            if not c:
                if target_inside:
                    if not ins and _check_literals(st, cube_in_req):
                        yield (b0, b1, dd, ww, 1, 1), (4, None)
                    elif ins and dd:
                        # Already inside; closing handles composition
                        yield (b0, b1, dd, ww, 1, 1), (4, None)
                else:
                    if not ins and _check_literals(st, cube_table_req):
                        yield (b0, b1, dd, ww, 1, 0), (4, None)
                    elif ins and learned_pre.get('cube_out_of_drawer_count', 0) > 0:
                        yield (b0, b1, dd, ww, 1, 0), (4, None)

        queue = deque([(start, [])])
        seen = {start}
        first_action = None
        while queue:
            v, path = queue.popleft()
            if is_goal(v):
                first_action = path[0]
                break
            for vv, act in successors_sam(v):
                if vv not in seen:
                    seen.add(vv)
                    queue.append((vv, path + [act]))
        if first_action is None:
            return None
        k, u = first_action
    else:
        def successors_std(v):
            b0, b1, dd, ww, c = v
            yield (1 - b0, b1, dd, ww, c), (0, float(1 - b0))
            yield (b0, 1 - b1, dd, ww, c), (1, float(1 - b1))
            if mode == 'precondition_free' or b0:
                yield (b0, b1, 1 - dd, ww, c), (2, float(support['drawer_open']) if not dd else desired_drawer)
            if mode == 'precondition_free' or b1:
                yield (b0, b1, dd, 1 - ww, c), (3, SEM['window_endpoints'][1 - ww])
            if not c and (mode == 'precondition_free' or (not target_inside or (dd and b0))):
                yield (b0, b1, dd, ww, 1), (4, None)

        queue = deque([(start_discrete, [])])
        seen = {start_discrete}
        first_action = None
        while queue:
            v, path = queue.popleft()
            if v == goal_discrete:
                first_action = path[0]
                break
            for vv, act in successors_std(v):
                if vv not in seen:
                    seen.add(vv)
                    queue.append((vv, path + [act]))
        if first_action is None:
            return None
        k, u = first_action

    request: dict[str, Any] = dict(skill=k, target=u)
    if k == 4:
        if not target_inside:
            request['target'] = g[:3].copy()
        else:
            centers = np.asarray([c['relative'] for c in support['centers']], dtype=np.float64)
            states = np.broadcast_to(s, (len(centers), len(s))).copy()
            states[:, :3] = centers + beta * s[5]
            qs, valid_cand = closing_targets(states, np.broadcast_to(g, states.shape), beta)
            if not valid_cand.any():
                if mode == 'precondition_free':
                    # Even when drawer is closed / invalid, precondition-free attempts placement directly
                    request['target'] = (g[:3] - beta * g[5] + beta * s[5]).copy()
                    return request
                return None
            err = np.linalg.norm(centers + qs[:, None] * beta - g[:3], axis=-1)
            w_count, w_drawer, w_cube = weights
            counts = np.asarray([c['count'] for c in support['centers']], dtype=np.float64)
            scores = w_count * np.log1p(counts) - w_drawer * np.abs(qs - g[5]) - w_cube * err
            best = int(np.argmax(np.where(valid_cand, scores, -np.inf)))
            request.update(
                target=states[best, :3],
                planned_drawer=float(qs[best]),
                support_count=support['centers'][best]['count'],
                predicted_final_error=float(err[best]),
            )
    return request


def _snap_request_to_candidate(
    s: np.ndarray,
    goal: np.ndarray,
    support: dict[str, Any],
    req: dict[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Snap to the same float32 candidates used in Scene evaluation."""
    from experiments.scene_data import candidate_requests

    kinds, targets, valid = candidate_requests(s, goal, support)
    k = int(req['skill'])
    u = request_target(s, req)
    err = np.linalg.norm((targets[0] - u) * MASK[k], axis=-1)
    elig = valid[0] & (kinds[0] == k) & (err <= SEM['candidate_duplicate_tolerance'])
    if elig.any():
        idx = int(np.argmin(np.where(elig, err, np.inf)))
        can = targets[0, idx]
        req['target'] = can[:3] if k == NAMES.index('cube') else float(can[k + 3])
    elif strict:
        raise AssertionError(f'Explicit planner request absent from candidate_requests: {req}')
    return req


def _actor_digest(replica: int) -> str:
    checkpoint = training_directory('actor', replica) / 'checkpoint.pkl.gz'
    return hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12]


def _cached_rows(path: Path, cond: dict, replica: int, digest: str):
    return read_episode_grid(
        path, CFG['environment']['tasks'], CFG['evaluation']['resets_per_task'],
        condition=cond['name'], mode=cond['mode'], weights=','.join(f'{w:g}' for w in cond['weights']),
        replica=replica, actor_sha256=digest,
    )


def run_shard_worker(condition_name: str, replica: int, force: bool = False) -> str:
    """Evaluate 1 condition x 1 frozen actor replica across tasks 1..5 x 20 paired resets (100 episodes)."""
    import jax
    from experiments.scene_evaluate import LocalExecution, make_env, native_goal_for_scoring
    from experiments.scene_train import load_model
    jax.config.update('jax_default_matmul_precision', 'highest')

    cond = next(c for c in CONDITIONS if c['name'] == condition_name)
    shard_path = OUT_DIR / 'shards' / f'{condition_name}_r{replica}.csv.gz'
    digest = _actor_digest(replica)
    if not force and _cached_rows(shard_path, cond, replica, digest) is not None:
        return str(shard_path)

    sam_report = run_sam_analysis(force=False)
    learned_pre = sam_report['learned_preconditions']

    with np.load(formal_path('public_data')) as z:
        mean = z['mean']
        std = z['std']
    sup_file = BASE_FORMAL / 'data/support.json'
    if not sup_file.exists():
        sup_file = BASE_EXAMPLES / 'data/support.json'
    support = json.loads(sup_file.read_text())
    actor, _ = load_model('actor', replica, development=False)

    env = make_env()
    horizon = int(CFG['environment']['horizon'])
    start_seed = int(CFG['seeds']['evaluation_start'])
    n_resets = int(CFG['evaluation']['resets_per_task'])
    tasks = list(CFG['environment']['tasks'])

    rows: list[dict[str, Any]] = []
    try:
        for task in tasks:
            for offset in range(n_resets):
                reset_seed = start_seed + offset
                ref_file = BASE_RESETS / f'task_{task}' / f'episode_{reset_seed}.json'
                if not ref_file.exists():
                    ref_file = BASE_FORMAL / 'evaluation/full' / f'replica_{replica}' / f'task_{task}' / f'episode_{reset_seed}.json'
                ref = json.loads(ref_file.read_text())

                np.random.seed(reset_seed)
                env.action_space.seed(reset_seed)
                ob, info = env.reset(seed=reset_seed, options={'task_id': task})
                ob = np.asarray(ob, dtype=np.float32)
                raw_goal = np.asarray(info['goal'], dtype=np.float32)
                init_sha = hashlib.sha256(ob.tobytes()).hexdigest()
                goal_sha = hashlib.sha256(raw_goal.tobytes()).hexdigest()
                if 'initial_observation_sha256' in ref and 'raw_goal_sha256' in ref:
                    assert init_sha == ref['initial_observation_sha256'], (task, reset_seed)
                    assert goal_sha == ref['raw_goal_sha256'], (task, reset_seed)
                else:
                    assert np.array_equal(ob, np.asarray(ref['initial_observation'], dtype=np.float32)), (task, reset_seed)
                    assert np.array_equal(raw_goal, np.asarray(ref['raw_goal'], dtype=np.float32)), (task, reset_seed)

                goal = semantics(raw_goal)
                active = None
                steps = 0
                success = False
                zero_actions = 0
                actor_calls = 0
                plan_none_steps = 0
                option_count = 0
                error = ''

                try:
                    while steps < horizon:
                        if active is None:
                            s = semantics(ob)
                            req = plan_scene(
                                s, goal, support,
                                mode=cond['mode'],
                                learned_pre=learned_pre,
                                weights=tuple(cond['weights']),
                            )
                            if req is not None:
                                if cond['mode'] == 'supplied':
                                    req = _snap_request_to_candidate(s, goal, support, req, strict=True)
                                elif cond['mode'] == 'sam_preconditions':
                                    req = _snap_request_to_candidate(s, goal, support, req, strict=False)
                                active = LocalExecution(actor, mean, std, support, handover=True)
                                active.start(ob, goal, req)
                                option_count += 1
                            else:
                                plan_none_steps += 1
                        if active is None:
                            action = np.zeros(env.action_space.shape, dtype=np.float64)
                            zero_actions += 1
                        else:
                            action = active.action(ob)
                            actor_calls += 1
                        assert np.isfinite(action).all()
                        ob, _, terminated, truncated, info = env.step(action)
                        ob = np.asarray(ob, dtype=np.float32)
                        steps += 1
                        assert np.isfinite(ob).all()
                        success = bool(info['success'])
                        if active is not None:
                            active.observe(ob)
                            if active.finished or success or terminated or truncated:
                                active = None
                        if success or terminated or truncated:
                            break
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    raise

                native_goal = native_goal_for_scoring(env, task)
                consistent = bool(goal_hit(
                    semantics(ob),
                    native_goal,
                    CFG['environment']['success_tolerance'] + CFG['environment']['scoring_slack'],
                ))
                if success and not consistent:
                    raise RuntimeError(f'Native/public mismatch on {condition_name} r{replica} t{task} s{reset_seed}')

                rows.append({
                    'condition': condition_name,
                    'mode': cond['mode'],
                    'weights': ','.join(f'{w:g}' for w in cond['weights']),
                    'replica': replica,
                    'actor_sha256': digest,
                    'task': task,
                    'reset': offset,
                    'reset_seed': reset_seed,
                    'official_success': int(success),
                    'actions': steps,
                    'C_H': steps if success else horizon,
                    'C_H_over_H': (steps if success else horizon) / float(horizon),
                    'actor_calls': actor_calls,
                    'zero_actions': zero_actions,
                    'plan_none_steps': plan_none_steps,
                    'option_count': option_count,
                    'initial_observation_sha256': init_sha,
                    'raw_goal_sha256': goal_sha,
                    'error': error,
                })
    finally:
        env.close()

    assert len(rows) == 100
    fieldnames = list(rows[0].keys())
    atomic_write_csv_gz(shard_path, rows, fieldnames)
    return str(shard_path)


def _paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 20261131) -> dict[str, Any]:
    """8-model paired statistics for a - b."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if np.all(diff == 0.0):
        t_stat, t_p, w_p = 0.0, 1.0, 1.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)
        try:
            w_res = stats.wilcoxon(diff, zero_method='wilcox', method='auto')
            w_p = float(w_res.pvalue)
        except ValueError:
            w_p = 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(20000, len(diff)))
    boot = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
    return {
        'diff_mean': mean_d,
        'diff_sd': sd_d,
        'ci95_low': float(ci_lo),
        'ci95_high': float(ci_hi),
        't_stat': t_stat,
        'p_ttest': t_p,
        'p_wilcoxon': w_p,
    }


def summarize_results() -> dict[str, Any]:
    """Aggregate all 7 conditions x 8 replicas = 5,600 episodes into summary.json & summary.csv."""
    sam_report = run_sam_analysis(force=False)
    all_rows: list[dict[str, Any]] = []
    digests = [_actor_digest(r) for r in range(8)]
    for cond in CONDITIONS:
        for replica in range(8):
            p = OUT_DIR / 'shards' / f"{cond['name']}_r{replica}.csv.gz"
            rows = _cached_rows(p, cond, replica, digests[replica])
            if rows is None:
                raise RuntimeError(f'Missing, stale or incomplete Scene evaluation: {p}')
            all_rows.extend(rows)

    assert len(all_rows) == 7 * 8 * 100 == 5600
    assert all(r['error'] == '' for r in all_rows)

    horizon = float(CFG['environment']['horizon'])
    cond_summaries: list[dict[str, Any]] = []
    per_model_s: dict[str, np.ndarray] = {}
    per_model_ch: dict[str, np.ndarray] = {}

    for cond in CONDITIONS:
        cname = cond['name']
        crows = [r for r in all_rows if r['condition'] == cname]
        m_s = []
        m_ch = []
        m_zero = []
        for replica in range(8):
            rrows = [r for r in crows if int(r['replica']) == replica]
            assert len(rrows) == 100
            m_s.append(100.0 * float(np.mean([int(r['official_success']) for r in rrows])))
            m_ch.append(float(np.mean([float(r['C_H']) for r in rrows])))
            m_zero.append(float(np.mean([int(r['zero_actions']) for r in rrows])))
        arr_s = np.asarray(m_s, dtype=np.float64)
        arr_ch = np.asarray(m_ch, dtype=np.float64)
        per_model_s[cname] = arr_s
        per_model_ch[cname] = arr_ch

        per_task = {}
        for task in range(1, 6):
            t_ms = []
            t_mch = []
            for replica in range(8):
                tr = [r for r in crows if int(r['replica']) == replica and int(r['task']) == task]
                assert len(tr) == 20
                t_ms.append(100.0 * float(np.mean([int(r['official_success']) for r in tr])))
                t_mch.append(float(np.mean([float(r['C_H']) for r in tr])))
            per_task[f'task_{task}'] = {
                'S_mean': float(np.mean(t_ms)),
                'S_sd': float(np.std(t_ms, ddof=1)),
                'C_H_mean': float(np.mean(t_mch)),
                'C_H_over_H_mean': float(np.mean(t_mch) / horizon),
            }

        cond_summaries.append({
            'condition': cname,
            'mode': cond['mode'],
            'weights': list(cond['weights']),
            'description': cond['description'],
            'models': 8,
            'episodes': len(crows),
            'S_mean': float(np.mean(arr_s)),
            'S_sd': float(np.std(arr_s, ddof=1)),
            'C_H_mean': float(np.mean(arr_ch)),
            'C_H_sd': float(np.std(arr_ch, ddof=1)),
            'C_H_over_H_mean': float(np.mean(arr_ch) / horizon),
            'C_H_over_H_sd': float(np.std(arr_ch / horizon, ddof=1)),
            'mean_zero_actions': float(np.mean(m_zero)),
            'per_model_S': m_s,
            'per_model_C_H': m_ch,
            'per_task': per_task,
        })

    # Compare with the same actors and paired resets from the full Scene planner.
    anchor = cond_summaries[0]
    corr_csv = BASE_FORMAL / 'summary/model_results.csv'
    if corr_csv.exists():
        with corr_csv.open('r') as f:
            ref_rows = [r for r in csv.DictReader(f) if r['method'] == 'full']
        ref_s = [float(r['success_percent']) for r in sorted(ref_rows, key=lambda x: int(x['replica']))]
        ref_ch = [float(r['C_H']) for r in sorted(ref_rows, key=lambda x: int(x['replica']))]
        anchor_max_s_diff = float(np.max(np.abs(np.asarray(anchor['per_model_S']) - np.asarray(ref_s))))
        anchor_max_ch_diff = float(np.max(np.abs(np.asarray(anchor['per_model_C_H']) - np.asarray(ref_ch))))
        assert anchor_max_s_diff < 1e-6, f'Parity anchor diverged: {anchor_max_s_diff}'
    else:
        anchor_max_s_diff = None
        anchor_max_ch_diff = None

    # Paired contrasts vs ours_supplied
    contrasts = {}
    ref_s_arr = per_model_s['ours_supplied']
    ref_ch_arr = per_model_ch['ours_supplied']
    for cname in per_model_s:
        if cname == 'ours_supplied':
            continue
        contrasts[f'{cname}_minus_supplied'] = {
            'S_pp': _paired_stats(per_model_s[cname], ref_s_arr),
            'C_H': _paired_stats(per_model_ch[cname], ref_ch_arr),
        }

    # Weight sweep spread
    weight_names = ['ours_supplied', 'weights_1_1_1', 'weights_0_40_10', 'weights_1_10_40', 'weights_0_0_0']
    weight_means = [c['S_mean'] for c in cond_summaries if c['condition'] in weight_names]
    weight_spread_pp = float(max(weight_means) - min(weight_means))

    # Write flat CSV
    csv_rows = []
    for c in cond_summaries:
        row = {
            'condition': c['condition'],
            'mode': c['mode'],
            'weights': ','.join(str(x) for x in c['weights']),
            'episodes': c['episodes'],
            'S_mean': f"{c['S_mean']:.4f}",
            'S_sd': f"{c['S_sd']:.4f}",
            'C_H_mean': f"{c['C_H_mean']:.4f}",
            'C_H_sd': f"{c['C_H_sd']:.4f}",
            'C_H_over_H_mean': f"{c['C_H_over_H_mean']:.4f}",
            'C_H_over_H_sd': f"{c['C_H_over_H_sd']:.4f}",
        }
        for t in range(1, 6):
            row[f'task_{t}_S'] = f"{c['per_task'][f'task_{t}']['S_mean']:.2f}"
        csv_rows.append(row)
    csv_path = OUT_DIR / 'summary.csv'
    csv_tmp = OUT_DIR / f'summary.csv.{os.getpid()}.tmp'
    with csv_tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    os.replace(csv_tmp, csv_path)

    summary = {
        'complete': True,
        'errors': 0,
        'total_episodes': len(all_rows),
        'anchor_parity_vs_scene_full': {
            'max_model_S_diff_pp': anchor_max_s_diff,
            'max_model_C_H_diff': anchor_max_ch_diff,
        },
        'sam_analysis': sam_report,
        'conditions': cond_summaries,
        'paired_contrasts_vs_supplied': contrasts,
        'weight_sweep_S_min_pp': float(min(weight_means)),
        'weight_sweep_S_max_pp': float(max(weight_means)),
        'weight_sweep_S_spread_pp': weight_spread_pp,
    }
    atomic_write_json(OUT_DIR / 'summary.json', summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', nargs='?', default='run', choices=('sam', 'worker', 'run', 'summarize'))
    p.add_argument('--condition', choices=[c['name'] for c in CONDITIONS])
    p.add_argument('--conditions', nargs='+', choices=[c['name'] for c in CONDITIONS],
                   default=[c['name'] for c in CONDITIONS])
    p.add_argument('--replica', type=int, choices=range(8))
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    if args.command == 'sam':
        rep = run_sam_analysis(force=args.force)
        print(json.dumps(rep, indent=2))
    elif args.command == 'worker':
        assert args.condition is not None and args.replica is not None
        out = run_shard_worker(args.condition, args.replica, force=args.force)
        print(out, flush=True)
    elif args.command == 'summarize':
        res = summarize_results()
        print(json.dumps({'complete': res['complete'], 'total_episodes': res['total_episodes'],
                          'weight_spread_pp': res['weight_sweep_S_spread_pp']}, indent=2))
    else:
        t0 = time.monotonic()
        run_sam_analysis(force=args.force and len(args.conditions) == len(CONDITIONS))
        jobs = [(cname, r) for cname in args.conditions for r in range(8)]
        workers = max(1, min(args.workers, len(jobs), 24))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_shard_worker, c, r, args.force) for c, r in jobs]
            done = 0
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 14 == 0 or done == len(futs):
                    print(f'[scene_preconditions] {done}/{len(futs)} shards completed ({time.monotonic() - t0:.1f}s)', flush=True)
        res = summarize_results()
        print(f'[scene_preconditions COMPLETE] {res["total_episodes"]} eps in {time.monotonic() - t0:.1f}s; '
              f'anchor diff={res["anchor_parity_vs_scene_full"]}', flush=True)


if __name__ == '__main__':
    main()
