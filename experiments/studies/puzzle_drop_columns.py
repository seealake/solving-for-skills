#!/usr/bin/env python3
"""Test dropped dictionary columns on the 120 sampled Puzzle 4x6 goals."""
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
import json
import pickle
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VENDORED_ORS = ROOT / 'third_party/occupancy_reward_shaping'
IMPLS = VENDORED_ORS / 'impls'
for _p in (ROOT, VENDORED_ORS, IMPLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.studies.gf2_rref import (
    GF2RREFSystem,
    RankDeficientPlannerExecutor,
    decode_semantic_bits,
    measure_rref_solve_microseconds,
)
from experiments.studies.shard_utils import RESETS, completed_shard, load_episodes, publish_summary
from experiments.studies.puzzle_planning_eval import (
    ACTOR_CFG_PATH,
    SOPS_DIR,
    load_canonical_actor,
    load_dictionary,
)

OUT_DIR = ROOT / 'results/studies/puzzle_drop_columns'
DROP_COUNTS = (1, 2, 4)
MASKS_PER_D = 3


def load_4x6_new_targets() -> list[dict[str, Any]]:
    """Load the exact 120 `new_targets` tasks for Puzzle 4x6."""
    tasks = json.loads((SOPS_DIR / 'tasks/puzzle_4x6/variant_0/tasks.json').read_text())
    out = []
    for t in tasks:
        if t['panel'] == 'new_targets':
            out.append(dict(
                task_id=int(t['task']),
                rank=int(t['rank']),
                init_bits=np.asarray(t['init_button_states'], dtype=np.uint8),
                goal_bits=np.asarray(t['goal_button_states'], dtype=np.uint8),
            ))
    if len(out) != 120 or {task['task_id'] for task in out} != set(range(120)):
        raise ValueError('Expected all 120 distinct Puzzle 4x6 new targets')
    return out


def generate_drop_masks(d: int, count: int) -> list[list[int]]:
    """Deterministic pre-registered column-drop masks without replacement (capped at C(24, d))."""
    target_count = min(int(count), math.comb(24, int(d)))
    rng = np.random.default_rng(np.random.SeedSequence([20261121, 201, int(d)]))
    masks: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    while len(masks) < target_count:
        cols = tuple(sorted(int(c) for c in rng.choice(24, size=int(d), replace=False)))
        if cols not in seen:
            seen.add(cols)
            masks.append(list(cols))
    return masks


def load_paired_ors_policy(replica: int, env: Any, ors_root: str | Path | None = None):
    """Restore only the continuous GCIQL actor from a trusted upstream ORS run."""
    root = ors_root or os.environ.get('ORS_CHECKPOINT_ROOT')
    if not root:
        raise FileNotFoundError('Set ORS_CHECKPOINT_ROOT or use the documented no-ORS variant.')
    run_dir = Path(root).expanduser() / f'replica_{replica}'
    flags = json.loads((run_dir / 'flags.json').read_text(encoding='utf-8'))
    cfg = flags['agent']
    if (flags['env_name'] != 'puzzle-4x6-play-v0' or cfg['agent_name'] != 'gciql'
            or cfg.get('discrete') or cfg.get('encoder') is not None):
        raise ValueError(f'Expected a state-based Puzzle 4x6 ORS GCIQL policy: {run_dir}')

    import flax
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from third_party.occupancy_reward_shaping.impls.utils.networks import GCActor

    with (run_dir / 'params_1000000.pkl').open('rb') as f:
        params = pickle.load(f)['agent']['network']['params']['modules_actor']
    model = GCActor(hidden_dims=tuple(cfg['actor_hidden_dims']), action_dim=env.action_space.shape[0],
                    state_dependent_std=False, const_std=cfg['const_std'])
    obs = jnp.zeros((1, *env.observation_space.shape), dtype=jnp.float32)
    template = model.init(jax.random.PRNGKey(flags['seed']), obs, obs)['params']
    params = flax.serialization.from_state_dict(template, params)
    if jax.tree.map(np.shape, template) != jax.tree.map(np.shape, params):
        raise ValueError(f'ORS actor parameter shape mismatch: {run_dir}')

    @jax.jit
    def sample_actions(observations, goals, temperature, seed):
        dist = model.apply({'params': params}, observations, goals, temperature=temperature)
        return jnp.clip(dist.sample(seed=seed), -1, 1)

    actor_seed = json.loads(ACTOR_CFG_PATH.read_text())['actor_seeds'][replica]
    return SimpleNamespace(sample_actions=sample_actions), int(flags['seed']), actor_seed, str(run_dir)


def run_stage1_abstract() -> dict[str, Any]:
    """Verify 100% precision/recall reachability certification across 100 random masks per d."""
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proto, inv = load_dictionary()
    tasks = load_4x6_new_targets()
    deltas = np.asarray([t['init_bits'] ^ t['goal_bits'] for t in tasks], dtype=np.uint8)
    oracle_x = (deltas @ inv.T) & 1  # (120, 24), x_j for each task

    rows = []
    summary_by_d = []
    for d in DROP_COUNTS:
        masks = generate_drop_masks(d, 100)
        precisions, recalls, reach_fracs, solve_us = [], [], [], []
        for m_idx, drop_cols in enumerate(masks):
            keep_cols = [c for c in range(24) if c not in set(drop_cols)]
            sub_proto = proto[keep_cols]
            rref = GF2RREFSystem(sub_proto)
            assert rref.rank == 24 - d and rref.nullity == 0

            gt_reach = np.all(oracle_x[:, drop_cols] == 0, axis=1)
            pred_reach = np.asarray([rref.is_reachable(delta) for delta in deltas], dtype=bool)
            assert np.array_equal(gt_reach, pred_reach)

            # Verify exact unreachability TP/TN/FP/FN
            unreach_gt = ~gt_reach
            unreach_pred = ~pred_reach
            tp = int(np.sum(unreach_gt & unreach_pred))
            fp = int(np.sum(~unreach_gt & unreach_pred))
            fn = int(np.sum(unreach_gt & ~unreach_pred))
            tn = int(np.sum(~unreach_gt & ~unreach_pred))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            precisions.append(prec)
            recalls.append(rec)
            reach_fracs.append(float(np.mean(gt_reach)))

            bench = measure_rref_solve_microseconds(rref, deltas, mode='min_weight', repeats=3)
            solve_us.append(bench['median_us'])
            rows.append(dict(
                d=d, mask_idx=m_idx, drop_cols=json.dumps(drop_cols),
                reachable=int(np.sum(gt_reach)), unreachable=int(np.sum(unreach_gt)),
                tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec,
                median_solve_us=bench['median_us'],
            ))

        summary_by_d.append(dict(
            d=d,
            masks=len(masks),
            queries=len(masks) * len(tasks),
            precision_mean=float(np.mean(precisions)),
            precision_min=float(np.min(precisions)),
            recall_mean=float(np.mean(recalls)),
            recall_min=float(np.min(recalls)),
            reachable_fraction_mean=float(np.mean(reach_fracs)),
            reachable_fraction_sd=float(np.std(reach_fracs, ddof=1)),
            solve_us_median=float(np.median(solve_us)),
        ))

    with (OUT_DIR / 'stage1_abstract_masks.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    out = dict(
        complete=True,
        wall_seconds=time.monotonic() - t0,
        tasks_per_mask=len(tasks),
        by_d=summary_by_d,
    )
    (OUT_DIR / 'stage1_abstract_summary.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'DROP_COLUMNS_STAGE1_COMPLETE in {out["wall_seconds"]:.2f}s')
    return out


def load_paired_paper_reference() -> dict[str, dict[tuple[int, int], tuple[float, float]]]:
    """Read-only lookup of frozen paper `ORS` and `full` episode metrics on Puzzle 4x6 `new_targets`."""
    ref: dict[str, dict[tuple[int, int], tuple[float, float]]] = {}
    base_dir = SOPS_DIR / 'evaluation/puzzle_4x6/variant_0/new_targets'
    if not base_dir.exists():
        return ref
    for method in ('ORS', 'full'):
        m_map: dict[tuple[int, int], tuple[float, float]] = {}
        for rep in range(8):
            p = base_dir / method / f'replica_{rep}' / 'checkpoint_1000000/none/level_0'
            for tid in range(120):
                ep_path = p / f'task_{tid:03d}_episodes.csv.gz'
                with gzip.open(ep_path, 'rt') as f:
                    task_rows = list(csv.DictReader(f))
                if len(task_rows) != RESETS or {int(r['reset']) for r in task_rows} != set(range(RESETS)):
                    raise ValueError(f'Incomplete paired reference: {ep_path}')
                if any(r['method'] != method or int(r['replica']) != rep or int(r['task']) != tid for r in task_rows):
                    raise ValueError(f'Mismatched paired reference: {ep_path}')
                s_rate = sum(int(r['official_success']) for r in task_rows) / len(task_rows)
                c_norm = sum(float(r['C_H']) for r in task_rows) / (len(task_rows) * 1000.0)
                m_map[(rep, tid)] = (s_rate, c_norm)
        ref[method] = m_map
    return ref


# Worker context
_CTX: dict[str, Any] = {}


def _init_worker(replica: int, need_ors: bool) -> None:
    import jax
    from experiments.puzzle_execution import make_env

    jax.config.update('jax_default_matmul_precision', 'highest')
    if not _CTX:
        proto, inv = load_dictionary()
        env = make_env('puzzle_4x6', variant=0)
        _CTX.update(proto=proto, inv=inv, env=env, ors_models={}, ors_seeds={}, actors={})
    if replica not in _CTX['actors']:
        actor, rec = load_canonical_actor(replica)
        # Warmup JIT once for replica
        dummy_obs = np.zeros((1, 115), dtype=np.float32)
        dummy_eff = _CTX['proto'][0][None, :].astype(np.float32)
        _ = actor.actions(dummy_obs, dummy_eff)
        _CTX['actors'][replica] = (actor, rec)
    if need_ors and replica not in _CTX['ors_models']:
        ors_model, base_seed, actor_seed, run_dir = load_paired_ors_policy(replica, _CTX['env'])
        dummy_obs = np.zeros(115, dtype=np.float32)
        dummy_goal = np.zeros(115, dtype=np.float32)
        _ = ors_model.sample_actions(observations=dummy_obs, goals=dummy_goal, temperature=0.0, seed=jax.random.PRNGKey(0))
        _CTX['ors_models'][replica] = ors_model
        _CTX['ors_seeds'][replica] = dict(base_seed=base_seed, actor_seed=actor_seed, run_dir=run_dir)


def _eval_shard(job: dict[str, Any]) -> dict[str, Any]:
    d = job['d']
    mask_idx = job['mask_idx']
    drop_cols = job['drop_cols']
    policy_mode = job['policy_mode']  # 'rref_abstain' or 'rref_ors_fallback'
    replica = job['replica']
    shard_dir = Path(job['shard_dir'])
    shard_dir.mkdir(parents=True, exist_ok=True)
    summary_file = shard_dir / 'summary.json'
    cached = completed_shard(job)
    if cached is not None:
        return cached[0]

    import jax
    from experiments.puzzle_evaluation_config import PANELS, seed as original_seed

    need_ors = policy_mode == 'rref_ors_fallback'
    _init_worker(replica, need_ors=need_ors)
    env = _CTX['env']
    proto = _CTX['proto']
    inv = _CTX['inv']
    actor, rec = _CTX['actors'][replica]
    ors_model = _CTX['ors_models'].get(replica)

    keep_cols = [c for c in range(24) if c not in set(drop_cols)]
    sub_proto = proto[keep_cols]
    rref = GF2RREFSystem(sub_proto)
    assert rref.rank == 24 - d and rref.nullity == 0

    actor_fn = lambda obs, eff: np.asarray(actor.actions(obs[None, :], eff[None, :])[0], dtype=np.float32)

    started = time.monotonic()
    ep_rows: list[dict[str, Any]] = []

    for t in job['tasks']:
        tid = int(t['task_id'])
        init_b = np.asarray(t['init_bits'], dtype=np.uint8)
        goal_b = np.asarray(t['goal_bits'], dtype=np.uint8)
        delta0 = (init_b ^ goal_b).astype(np.uint8)
        oracle_coeffs = (inv @ delta0) & 1
        gt_reachable = bool(np.all(oracle_coeffs[drop_cols] == 0))
        pred_reachable = rref.is_reachable(delta0)
        assert gt_reachable == pred_reachable

        ref_npz = SOPS_DIR / f'resets/puzzle_4x6/variant_0/new_targets/task_{tid:03d}.npz'
        with np.load(ref_npz) as raw:
            sops_refs = {k: raw[k] for k in raw.files}

        for reset in range(RESETS):
            reset_seed = int(sops_refs['reset_seeds'][reset])
            action_seed = int(sops_refs['action_seeds'][reset])
            cursor_24 = int(np.random.default_rng(
                original_seed('cursor', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'], task=tid, reset=reset)
            ).integers(24))
            cursor = cursor_24 % rref.m_skills

            env.action_space.seed(action_seed)
            obs, info = env.reset(
                seed=reset_seed,
                options={'task_info': {'init_button_states': init_b.copy(), 'goal_button_states': goal_b.copy()}},
            )
            obs = np.asarray(obs, dtype=np.float32)
            goal = np.asarray(info['goal'], dtype=np.float32)
            np.testing.assert_array_equal(obs, sops_refs['observations'][reset])
            np.testing.assert_array_equal(goal, sops_refs['goals'][reset])
            assert np.array_equal(decode_semantic_bits(obs, 24), init_b)
            assert np.array_equal(decode_semantic_bits(goal, 24), goal_b)

            ors_key = jax.random.PRNGKey(original_seed(
                'scheduling', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'],
                method=11, model=replica, task=tid, reset=reset,
            )) if need_ors else None

            def _ors_fn(o: np.ndarray, g: np.ndarray, k=ors_key) -> np.ndarray:
                return np.asarray(ors_model.sample_actions(observations=o, goals=g, temperature=0.0, seed=k), dtype=np.float32)

            executor = RankDeficientPlannerExecutor(
                actor_fn,
                rref,
                goal_b,
                cursor,
                planner_mode='rref_min_weight',
                unreachable_policy='ors_fallback' if need_ors else 'abstain',
                ors_fn=_ors_fn if need_ors else None,
                option_horizon=48,
                action_dim=5,
            )

            success = False
            error = ''
            steps = 0
            # Note: for unreachable + abstain, loop stops cleanly at step 0 with 0 env.steps!
            for _ in range(1000):
                try:
                    act = executor.action(obs, goal_obs=goal)
                    if act is None:
                        if executor.stop_reason is None:
                            raise RuntimeError('Executor stopped early without stop_reason')
                        break
                    obs, _, terminated, truncated, info = env.step(act)
                    obs = np.asarray(obs, dtype=np.float32)
                    steps += 1
                    public = np.array_equal(decode_semantic_bits(obs, 24), goal_b)
                    success = bool(info.get('success', False))
                    if public != success:
                        raise RuntimeError('Native and public success disagree')
                    if success or terminated or truncated or steps == 1000:
                        executor.action(obs, goal_obs=goal, done=True)
                        break
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    break

            assert executor.actor_calls + executor.zero_actions + executor.ors_calls == executor.steps
            ep_rows.append(dict(
                d=d,
                mask_idx=mask_idx,
                drop_cols=json.dumps(drop_cols),
                policy_mode=policy_mode,
                replica=replica,
                actor_seed=int(rec['seed']),
                task_id=tid,
                full_rank_k=t['rank'],
                reset=reset,
                gt_reachable=int(gt_reachable),
                pred_reachable=int(pred_reachable),
                certified_unreachable_at_start=int(executor.certified_unreachable_at_start),
                official_success=int(success and not error),
                actions=steps,
                C_H=steps if (success and not error) else 1000,
                actor_calls=executor.actor_calls,
                zero_actions=executor.zero_actions,
                ors_calls=executor.ors_calls,
                options=len(executor.options),
                mid_episode_unreachable_exits=executor.mid_episode_unreachable_exits,
                reentered_col_space=executor.reentered_col_space,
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
    reach_rows = [r for r in ep_rows if r['gt_reachable'] == 1]
    unreach_rows = [r for r in ep_rows if r['gt_reachable'] == 0]
    summary = dict(
        complete=(errors == 0),
        d=d,
        mask_idx=mask_idx,
        policy_mode=policy_mode,
        replica=replica,
        episodes=len(ep_rows),
        errors=errors,
        reach_success_rate=float(np.mean([r['official_success'] for r in reach_rows])) if reach_rows else None,
        unreach_success_rate=float(np.mean([r['official_success'] for r in unreach_rows])) if unreach_rows else None,
        overall_success_rate=float(np.mean([r['official_success'] for r in ep_rows])),
        mean_C_H=float(np.mean([r['C_H'] for r in ep_rows])),
        wall_seconds=time.monotonic() - started,
    )
    tmp_sum = shard_dir / 'summary.json.tmp'
    tmp_sum.write_text(json.dumps(summary, indent=2) + '\n')
    tmp_sum.replace(summary_file)
    if errors:
        raise RuntimeError(f'Dropped-column shard failed with {errors} errors')
    return summary


def _evaluation_jobs(masks_per_d: int, fallback: str = 'both') -> list[dict[str, Any]]:
    if masks_per_d < 1:
        raise ValueError('At least one drop mask is required')
    tasks = load_4x6_new_targets()
    jobs = []
    # Chunk tasks into groups of 20 -> 6 shards per (d, mask_idx, policy_mode, replica)
    chunk = 20
    for d in DROP_COUNTS:
        masks = generate_drop_masks(d, masks_per_d)
        for mask_idx, drop_cols in enumerate(masks):
            if fallback == 'abstain':
                modes = ['rref_abstain']
            elif fallback == 'ors':
                modes = ['rref_ors_fallback'] if mask_idx == 0 else []
            else:
                modes = ['rref_abstain', 'rref_ors_fallback'] if mask_idx == 0 else ['rref_abstain']
            for pm in modes:
                for replica in range(8):
                    for s_idx in range(0, len(tasks), chunk):
                        shard_id = s_idx // chunk
                        jobs.append(dict(
                            d=d,
                            mask_idx=mask_idx,
                            drop_cols=drop_cols,
                            policy_mode=pm,
                            replica=replica,
                            shard_id=shard_id,
                            tasks=tasks[s_idx:s_idx + chunk],
                            shard_dir=str(OUT_DIR / 'shards' / f'd{d}_m{mask_idx}_{pm}' / f'replica_{replica}' / f'shard_{shard_id:02d}'),
                        ))

    # Group by replica to avoid swapping XLA graphs / policies within workers
    jobs.sort(key=lambda j: (j['policy_mode'], j['replica'], j['d'], j['mask_idx'], j['shard_id']))
    return jobs


def aggregate_step2a(
    wall_seconds: float = 0.0,
    masks_per_d: int = MASKS_PER_D,
    fallback: str = 'both',
) -> dict[str, Any]:
    """Aggregate all required Dropped-column shards plus paired ORS and full references."""
    all_rows = load_episodes(_evaluation_jobs(masks_per_d, fallback=fallback))

    paper_ref = load_paired_paper_reference()
    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for r in all_rows:
        d = int(r['d'])
        pm = r['policy_mode']
        groups.setdefault((d, pm, 'all_masks'), []).append(r)
        groups.setdefault((d, pm, f"mask_{int(r['mask_idx'])}"), []).append(r)

    summary_rows = []
    for (d, pm, scope), rows in sorted(groups.items()):
        # Per-replica means over (all masks in scope * tasks) -> honest 8-model mean +/- std
        rep_map: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            rep_map.setdefault(int(r['replica']), []).append(r)
        reps = sorted(rep_map.keys())

        def _rep_stats(pred_fn):
            s_vals, c_vals = [], []
            for rep in reps:
                sub = [x for x in rep_map[rep] if pred_fn(x)]
                if sub:
                    s_vals.append(100.0 * float(np.mean([int(x['official_success']) for x in sub])))
                    c_vals.append(float(np.mean([float(x['C_H']) for x in sub])) / 1000.0)
            return (
                float(np.mean(s_vals)) if s_vals else None,
                float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0,
                float(np.mean(c_vals)) if c_vals else None,
                float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0,
            )

        rs_m, rs_sd, rc_m, rc_sd = _rep_stats(lambda x: int(x['gt_reachable']) == 1)
        us_m, us_sd, uc_m, uc_sd = _rep_stats(lambda x: int(x['gt_reachable']) == 0)
        os_m, os_sd, oc_m, oc_sd = _rep_stats(lambda x: True)

        gt_u = np.array([int(x['gt_reachable']) == 0 for x in rows])
        pred_u = np.array([int(x['pred_reachable']) == 0 for x in rows])
        tp = int(np.sum(gt_u & pred_u))
        fp = int(np.sum(~gt_u & pred_u))
        fn = int(np.sum(gt_u & ~pred_u))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        reach_rows = [x for x in rows if int(x['gt_reachable']) == 1]
        unreach_rows = [x for x in rows if int(x['gt_reachable']) == 0]
        reenter_rate = float(np.mean([int(x['reentered_col_space']) > 0 for x in unreach_rows])) if unreach_rows else 0.0
        mid_exit_rate = float(np.mean([int(x['mid_episode_unreachable_exits']) > 0 for x in reach_rows])) if reach_rows else 0.0

        # Paired paper ORS / full computed strictly per replica on that replica's own tasks
        ref_stats = {}
        for ref_name in ('ORS', 'full'):
            rmap = paper_ref.get(ref_name, {})
            if rmap:
                r_s, u_s, o_s = [], [], []
                r_c, u_c, o_c = [], [], []
                for rep in reps:
                    rep_pairs = sorted({(int(x['mask_idx']), int(x['task_id']), int(x['gt_reachable'])) for x in rep_map[rep]})
                    rr = [rmap[(rep, tid)] for _, tid, gt in rep_pairs if gt == 1 and (rep, tid) in rmap]
                    uu = [rmap[(rep, tid)] for _, tid, gt in rep_pairs if gt == 0 and (rep, tid) in rmap]
                    aa = rr + uu
                    if rr:
                        r_s.append(100.0 * np.mean([s for s, _ in rr]))
                        r_c.append(np.mean([c for _, c in rr]))
                    if uu:
                        u_s.append(100.0 * np.mean([s for s, _ in uu]))
                        u_c.append(np.mean([c for _, c in uu]))
                    if aa:
                        o_s.append(100.0 * np.mean([s for s, _ in aa]))
                        o_c.append(np.mean([c for _, c in aa]))
                ref_stats[ref_name] = dict(
                    reach_s_mean=float(np.mean(r_s)) if r_s else None,
                    reach_c_mean=float(np.mean(r_c)) if r_c else None,
                    unreach_s_mean=float(np.mean(u_s)) if u_s else None,
                    unreach_c_mean=float(np.mean(u_c)) if u_c else None,
                    overall_s_mean=float(np.mean(o_s)) if o_s else None,
                    overall_c_mean=float(np.mean(o_c)) if o_c else None,
                )

        summary_rows.append(dict(
            d=d,
            policy_mode=pm,
            scope=scope,
            models=len(reps),
            episodes=len(rows),
            reachable_episodes=len(reach_rows),
            unreachable_episodes=len(unreach_rows),
            precision=precision,
            recall=recall,
            reach_s_mean=rs_m,
            reach_s_sd=rs_sd,
            reach_c_mean=rc_m,
            reach_c_sd=rc_sd,
            unreach_s_mean=us_m,
            unreach_s_sd=us_sd,
            unreach_c_mean=uc_m,
            unreach_c_sd=uc_sd,
            overall_s_mean=os_m,
            overall_s_sd=os_sd,
            overall_c_mean=oc_m,
            overall_c_sd=oc_sd,
            unreach_reentered_col_rate=reenter_rate,
            reach_mid_exit_rate=mid_exit_rate,
            paper_ORS=ref_stats.get('ORS'),
            paper_full=ref_stats.get('full'),
        ))

    flat_csv = []
    for row in summary_rows:
        base = {k: v for k, v in row.items() if k not in ('paper_ORS', 'paper_full')}
        for rn in ('paper_ORS', 'paper_full'):
            rd = row.get(rn) or {}
            base[f'{rn}_reach_s'] = rd.get('reach_s_mean')
            base[f'{rn}_reach_c'] = rd.get('reach_c_mean')
            base[f'{rn}_unreach_s'] = rd.get('unreach_s_mean')
            base[f'{rn}_overall_s'] = rd.get('overall_s_mean')
        flat_csv.append(base)

    out = dict(
        complete=True,
        wall_seconds=wall_seconds,
        drop_masks={str(d): generate_drop_masks(d, masks_per_d) for d in DROP_COUNTS},
        summary=summary_rows,
    )
    # A partial controller run must not replace the two-controller comparison.
    destination = OUT_DIR if fallback == 'both' else OUT_DIR / fallback
    destination.mkdir(parents=True, exist_ok=True)
    publish_summary(destination, flat_csv, out)
    print(f'DROP_COLUMNS_AGGREGATE_COMPLETE ({len(all_rows)} episodes)')
    for row in summary_rows:
        if row['scope'] in ('all_masks', 'mask_0'):
            ors_u = (row.get('paper_ORS') or {}).get('unreach_s_mean')
            ors_u_s = f'{ors_u:.2f}%' if ors_u is not None else '--'
            rs_s = f"{row['reach_s_mean']:.2f}±{row['reach_s_sd']:.2f}%" if row['reach_s_mean'] is not None else '--'
            rc_s = f"{row['reach_c_mean']:.3f}" if row['reach_c_mean'] is not None else '--'
            us_s = f"{row['unreach_s_mean']:.2f}±{row['unreach_s_sd']:.2f}%" if row['unreach_s_mean'] is not None else '--'
            os_s = f"{row['overall_s_mean']:.2f}%" if row['overall_s_mean'] is not None else '--'
            print(
                f"  d={row['d']} {row['policy_mode']:17s} {row['scope']:9s} | "
                f"Prec/Rec={100*row['precision']:.1f}/{100*row['recall']:.1f}% | "
                f"Reach S={rs_s} (C={rc_s}) | "
                f"Unreach S={us_s} (ORS={ors_u_s}, reenter={100*row['unreach_reentered_col_rate']:.1f}%) | "
                f"All S={os_s}"
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--masks-per-d', type=int, default=MASKS_PER_D)
    p.add_argument('--stage1-only', '--stage1', dest='stage1_only', action='store_true')
    p.add_argument('--aggregate-only', action='store_true')
    p.add_argument(
        '--fallback',
        choices=('abstain', 'ors', 'both'),
        default='both' if os.environ.get('ORS_CHECKPOINT_ROOT') else 'abstain',
        help='Unreachable-target policy mode(s) for closed-loop Stage 2 (default: abstain unless ORS_CHECKPOINT_ROOT is set).',
    )
    args = p.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate_step2a(masks_per_d=args.masks_per_d, fallback=args.fallback)
        return

    run_stage1_abstract()
    if args.stage1_only:
        return

    jobs = _evaluation_jobs(args.masks_per_d, fallback=args.fallback)
    log_path = OUT_DIR / 'progress.log'
    with log_path.open('a') as lf:
        lf.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] START jobs={len(jobs)} workers={min(args.workers, 24)}\n')

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 24))) as pool:
        for res in pool.map(_eval_shard, jobs):
            done += 1
            if done % 12 == 0 or done == len(jobs):
                msg = (
                    f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {done}/{len(jobs)} '
                    f"d={res['d']} m{res['mask_idx']} {res['policy_mode']} r{res['replica']} "
                    f"all_S={100*res['overall_success_rate']:.2f}% ({res['wall_seconds']:.1f}s)\n"
                )
                with log_path.open('a') as lf:
                    lf.write(msg)
                print(msg, end='', flush=True)

    aggregate_step2a(wall_seconds=time.monotonic() - t0, masks_per_d=args.masks_per_d, fallback=args.fallback)


if __name__ == '__main__':
    main()
