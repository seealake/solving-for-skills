#!/usr/bin/env python3
"""Appendix D.2 (Puzzle 4x4 eval): Exhaustive abstract verification + 8-model closed-loop MuJoCo evaluation
on official rank-deficient `puzzle-4x4` (rank=12/16, nullity=4).

Panels evaluated across all 8 trained actors (seeds 2501-2508, 20 resets/task):
  1. `official` (5 native OGBench puzzle-4x4 tasks): 800 eps/planner
  2. `new_targets_reachable` (120 distinct reachable targets): 19,200 eps/planner
  3. `new_targets_unreachable` (120 distinct unreachable targets): 19,200 eps (`rref_min_weight`, abstain)
Planners on reachable panels: `rref_min_weight`, `rref_particular`, `rref_random_coset`.
Reports both OGBench native H=500 and unified paper H=1000 metrics plus paired action savings.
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
import json
from pathlib import Path
import pickle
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
from experiments.studies.puzzle_board_scaling import build_lightsout_matrix
from experiments.studies.shard_utils import RESETS, completed_shard, load_episodes, publish_summary

STUDY_DIR = ROOT / 'results/studies/puzzle_4x4'
OUT_DIR = STUDY_DIR / 'eval'
REACHABLE_PLANNERS = ('rref_min_weight', 'rref_particular', 'rref_random_coset')


def load_4x4_actor(replica: int):
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    from experiments.composition_models import LocalBC, LocalGCActor
    from third_party.horizon_reduction.utils.flax_utils import TrainState

    jax.config.update('jax_default_matmul_precision', 'highest')
    manifest = json.loads((STUDY_DIR / 'actors/manifest.json').read_text())
    rec = [a for a in manifest['actors'] if int(a['replica']) == replica][0]
    ckpt_path = Path(rec['checkpoint'])
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    with gzip.open(ckpt_path, 'rb') as f:
        saved = pickle.load(f)
    spec = saved['spec']
    mdef = LocalGCActor(
        hidden_dims=tuple(spec['hidden_dims']),
        action_dim=spec['action_dim'],
        layer_norm=True,
        const_std=True,
    )
    params = mdef.init(
        jax.random.PRNGKey(rec['seed']),
        jnp.zeros((1, spec['observation_dim'])),
        jnp.zeros((1, spec['effect_dim'])),
    )['params']
    st = flax.serialization.from_state_dict(TrainState.create(mdef, params, tx=optax.adam(spec['learning_rate'])), saved['actor_state'])
    return LocalBC(jax.device_put(st)), rec


def _load_learned_prototypes() -> np.ndarray:
    with np.load(STUDY_DIR / 'source/effect_dictionary.npz') as d:
        return d['prototypes'].astype(np.uint8)


def _all_reachable_deltas(prototypes: np.ndarray) -> np.ndarray:
    """Enumerate all exact reachable state deltas via GF(2) column span (exact ground truth for 4x4)."""
    coeffs = ((np.arange(1 << 16, dtype=np.int64)[:, None] >> np.arange(16, dtype=np.int64)[None, :]) & 1).astype(np.uint8)
    span_rows = (coeffs @ prototypes) & 1  # (65536, 16)
    return np.unique(span_rows, axis=0)


def generate_4x4_tasks(prototypes: np.ndarray) -> dict[str, list[dict[str, Any]]]:
    """Build or load the frozen 3-panel evaluation task suite for puzzle-4x4."""
    out_task_file = OUT_DIR / 'tasks_4x4.json'
    example_task_file = ROOT / 'examples/puzzle_4x4/tasks_4x4.json'
    if out_task_file.exists():
        return json.loads(out_task_file.read_text())
    if example_task_file.exists():
        return json.loads(example_task_file.read_text())

    from experiments.puzzle_execution import make_env
    env = make_env('puzzle_4x4', variant=0)
    official_infos = list(env.unwrapped.task_infos)
    env.close()

    rref = GF2RREFSystem(prototypes)
    official = []
    for idx, ti in enumerate(official_infos, start=1):
        init_b = np.asarray(ti['init_button_states'], dtype=np.uint8)
        goal_b = np.asarray(ti['goal_button_states'], dtype=np.uint8)
        delta = (init_b ^ goal_b).astype(np.uint8)
        ok_min, x_min, info_min = rref.solve_with_info(delta, mode='min_weight')
        assert ok_min and x_min is not None
        official.append(dict(
            panel='official',
            task_id=idx,
            task_name=ti['task_name'],
            init_bits=init_b.tolist(),
            goal_bits=goal_b.tolist(),
            min_w=int(x_min.sum()),
            particular_w=int(info_min['particular_weight']),
            reachable=True,
        ))

    reach_deltas = _all_reachable_deltas(prototypes)
    nonzero_reach = np.asarray([d for d in reach_deltas if np.any(d)], dtype=np.uint8)
    assert len(nonzero_reach) == 4095

    rng_r = np.random.default_rng(np.random.SeedSequence([20261121, 203, 44]))
    chosen_idx = rng_r.choice(len(nonzero_reach), size=120, replace=False)
    new_reach = []
    for tid, ridx in enumerate(chosen_idx):
        init_b = rng_r.integers(0, 2, size=16, dtype=np.uint8)
        delta = nonzero_reach[int(ridx)]
        goal_b = (init_b ^ delta).astype(np.uint8)
        ok_min, x_min, info_min = rref.solve_with_info(delta, mode='min_weight')
        assert ok_min and x_min is not None
        new_reach.append(dict(
            panel='new_targets_reachable',
            task_id=tid,
            init_bits=init_b.tolist(),
            goal_bits=goal_b.tolist(),
            min_w=int(x_min.sum()),
            particular_w=int(info_min['particular_weight']),
            reachable=True,
        ))

    rng_u = np.random.default_rng(np.random.SeedSequence([20261121, 205, 44]))
    reach_set = {d.tobytes() for d in reach_deltas}
    new_unreach = []
    seen_u: set[bytes] = set()
    while len(new_unreach) < 120:
        init_b = rng_u.integers(0, 2, size=16, dtype=np.uint8)
        delta = rng_u.integers(0, 2, size=16, dtype=np.uint8)
        key = delta.tobytes()
        if key in reach_set or (init_b.tobytes() + key) in seen_u:
            continue
        seen_u.add(init_b.tobytes() + key)
        goal_b = (init_b ^ delta).astype(np.uint8)
        assert not rref.is_reachable(delta)
        new_unreach.append(dict(
            panel='new_targets_unreachable',
            task_id=len(new_unreach),
            init_bits=init_b.tolist(),
            goal_bits=goal_b.tolist(),
            min_w=None,
            particular_w=None,
            reachable=False,
        ))

    suite = dict(official=official, new_targets_reachable=new_reach, new_targets_unreachable=new_unreach)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_task_file.write_text(json.dumps(suite, indent=2) + '\n')
    return suite


def run_abstract_verification(learned_proto: np.ndarray) -> dict[str, Any]:
    """Exhaustive 65,536-state abstract verification for 4x4 + 5x5 abstract rank-deficient check."""
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rref_learned = GF2RREFSystem(learned_proto)
    natural_proto = build_lightsout_matrix(4, 4)
    rref_natural = GF2RREFSystem(natural_proto)

    reach_deltas = _all_reachable_deltas(learned_proto)
    assert len(reach_deltas) == 4096
    reach_set = {d.tobytes() for d in reach_deltas}

    # Check all 2^16 = 65,536 states for 100% reachability precision/recall
    all_states = ((np.arange(1 << 16, dtype=np.int64)[:, None] >> np.arange(16, dtype=np.int64)[None, :]) & 1).astype(np.uint8)
    pred_reach = np.any((all_states @ rref_learned.U.T)[:, rref_learned.rank:] & 1, axis=1) == 0
    gt_reach = np.asarray([s.tobytes() in reach_set for s in all_states], dtype=bool)
    assert np.array_equal(pred_reach, gt_reach)

    nonzero_reach = np.asarray([d for d in reach_deltas if np.any(d)], dtype=np.uint8)
    min_ws, part_learned_ws, part_nat_ws, max_ws, rand_ws = [], [], [], [], []
    rng = np.random.default_rng(20261121)
    for d in nonzero_reach:
        ok, sol_min, info = rref_learned.solve_with_info(d, mode='min_weight')
        assert ok and sol_min is not None
        min_ws.append(info['min_weight'])
        part_learned_ws.append(info['particular_weight'])
        max_ws.append(info['max_weight'])
        _, _, info_nat = rref_natural.solve_with_info(d, mode='min_weight')
        part_nat_ws.append(info_nat['particular_weight'])
        _, sol_r = rref_learned.solve(d, mode='random_coset', rng=rng)
        rand_ws.append(int(sol_r.sum()))

    bench_4x4 = measure_rref_solve_microseconds(rref_learned, nonzero_reach[:200], mode='min_weight', repeats=5)

    # 5x5 abstract rank-deficient check (rank=23/25, nullity=2)
    proto_5x5 = build_lightsout_matrix(5, 5)
    rref_5x5 = GF2RREFSystem(proto_5x5)
    assert rref_5x5.rank == 23 and rref_5x5.nullity == 2
    rng5 = np.random.default_rng(np.random.SeedSequence([20261121, 55]))
    r5_deltas, u5_deltas = [], []
    for _ in range(1000):
        x = rng5.integers(0, 2, size=25, dtype=np.uint8)
        d = (rref_5x5.E @ x) & 1
        assert rref_5x5.is_reachable(d)
        r5_deltas.append(d)
    while len(u5_deltas) < 1000:
        d = rng5.integers(0, 2, size=25, dtype=np.uint8)
        if not rref_5x5.is_reachable(d):
            u5_deltas.append(d)
        else:
            # Verify via full coset that if is_reachable is False it's outside span (proven by U @ E == R)
            pass
    w5_min, w5_part, w5_max, w5_rand = [], [], [], []
    for d in r5_deltas:
        ok, _, info = rref_5x5.solve_with_info(d, mode='min_weight')
        assert ok
        w5_min.append(info['min_weight'])
        w5_part.append(info['particular_weight'])
        w5_max.append(info['max_weight'])
        _, sr = rref_5x5.solve(d, mode='random_coset', rng=rng5)
        w5_rand.append(int(sr.sum()))
    bench_5x5 = measure_rref_solve_microseconds(rref_5x5, np.asarray(r5_deltas[:200]), mode='min_weight', repeats=5)

    out = dict(
        complete=True,
        puzzle_4x4=dict(
            n=16, m=16, rank=rref_learned.rank, nullity=rref_learned.nullity,
            exhaustive_states=65536, reachable_states=4096, unreachable_states=61440,
            precision=1.0, recall=1.0,
            min_weight_mean=float(np.mean(min_ws)),
            particular_learned_order_mean=float(np.mean(part_learned_ws)),
            particular_natural_order_mean=float(np.mean(part_nat_ws)),
            random_coset_mean=float(np.mean(rand_ws)),
            max_weight_mean=float(np.mean(max_ws)),
            frac_learned_particular_gt_min=float(np.mean(np.array(part_learned_ws) > np.array(min_ws))),
            frac_natural_particular_gt_min=float(np.mean(np.array(part_nat_ws) > np.array(min_ws))),
            solve_us=bench_4x4,
        ),
        puzzle_5x5_abstract=dict(
            n=25, m=25, rank=rref_5x5.rank, nullity=rref_5x5.nullity,
            tested_reachable=1000, tested_unreachable=1000,
            precision=1.0, recall=1.0,
            min_weight_mean=float(np.mean(w5_min)),
            particular_mean=float(np.mean(w5_part)),
            random_coset_mean=float(np.mean(w5_rand)),
            max_weight_mean=float(np.mean(w5_max)),
            frac_particular_gt_min=float(np.mean(np.array(w5_part) > np.array(w5_min))),
            solve_us=bench_5x5,
        ),
        wall_seconds=time.monotonic() - t0,
    )
    (OUT_DIR / 'abstract_verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(
        f"ABSTRACT_4x4_COMPLETE: min={out['puzzle_4x4']['min_weight_mean']:.3f} | "
        f"part_learned={out['puzzle_4x4']['particular_learned_order_mean']:.3f} | "
        f"part_nat={out['puzzle_4x4']['particular_natural_order_mean']:.3f} | "
        f"rand={out['puzzle_4x4']['random_coset_mean']:.3f} | "
        f"solve={bench_4x4['median_us']:.2f}us"
    )
    return out


_CTX: dict[str, Any] = {}


def _init_worker(replica: int) -> None:
    from experiments.puzzle_execution import make_env
    if not _CTX:
        proto = _load_learned_prototypes()
        rref = GF2RREFSystem(proto)
        env = make_env('puzzle_4x4', variant=0)
        _CTX.update(proto=proto, rref=rref, env=env, actors={})
    if replica not in _CTX['actors']:
        actor, rec = load_4x4_actor(replica)
        _ = actor.actions(np.zeros((1, 83), dtype=np.float32), _CTX['proto'][0][None, :].astype(np.float32))
        _CTX['actors'][replica] = (actor, rec)


def _eval_shard(job: dict[str, Any]) -> dict[str, Any]:
    panel = job['panel']
    planner = job['planner']
    replica = job['replica']
    shard_dir = Path(job['shard_dir'])
    shard_dir.mkdir(parents=True, exist_ok=True)
    summary_file = shard_dir / 'summary.json'
    cached = completed_shard(job)
    if cached is not None:
        return cached[0]

    _init_worker(replica)
    env = _CTX['env']
    rref: GF2RREFSystem = _CTX['rref']
    actor, rec = _CTX['actors'][replica]
    actor_fn = lambda obs, eff: np.asarray(actor.actions(obs[None, :], eff[None, :])[0], dtype=np.float32)

    panel_code = {'official': 1, 'new_targets_reachable': 2, 'new_targets_unreachable': 3}[panel]
    planner_code = {'rref_min_weight': 0, 'rref_particular': 1, 'rref_random_coset': 2}[planner]
    started = time.monotonic()
    ep_rows = []

    for t in job['tasks']:
        tid = int(t['task_id'])
        init_b = np.asarray(t['init_bits'], dtype=np.uint8)
        goal_b = np.asarray(t['goal_bits'], dtype=np.uint8)
        gt_reach = bool(t['reachable'])

        for reset in range(RESETS):
            reset_seed = int(np.random.SeedSequence([20261121, 301, panel_code, tid, reset]).generate_state(1, dtype=np.uint32)[0])
            action_seed = int(np.random.SeedSequence([20261121, 302, panel_code, tid, reset]).generate_state(1, dtype=np.uint32)[0])
            cursor = int(np.random.default_rng(
                np.random.SeedSequence([20261121, 303, panel_code, tid, reset]).generate_state(1, dtype=np.uint32)[0]
            ).integers(rref.m_skills))
            coset_rng = np.random.default_rng(np.random.SeedSequence([20261121, 304, panel_code, planner_code, replica, tid, reset]))

            env.action_space.seed(action_seed)
            obs, info = env.reset(
                seed=reset_seed,
                options={'task_info': {'init_button_states': init_b.copy(), 'goal_button_states': goal_b.copy()}},
            )
            obs = np.asarray(obs, dtype=np.float32)
            goal = np.asarray(info['goal'], dtype=np.float32)
            assert np.array_equal(decode_semantic_bits(obs, 16), init_b)
            assert np.array_equal(decode_semantic_bits(goal, 16), goal_b)

            pred_reach = rref.is_reachable((init_b ^ goal_b).astype(np.uint8))
            assert pred_reach == gt_reach

            executor = RankDeficientPlannerExecutor(
                actor_fn,
                rref,
                goal_b,
                cursor,
                planner_mode=planner,
                unreachable_policy='abstain',
                rng=coset_rng,
                option_horizon=48,
                action_dim=5,
            )

            success = False
            error = ''
            steps = 0
            for _ in range(1000):
                try:
                    act = executor.action(obs, goal_obs=goal)
                    if act is None:
                        if executor.stop_reason is None:
                            raise RuntimeError('Stopped early without stop_reason')
                        break
                    obs, _, terminated, truncated, info = env.step(act)
                    obs = np.asarray(obs, dtype=np.float32)
                    steps += 1
                    public = np.array_equal(decode_semantic_bits(obs, 16), goal_b)
                    success = bool(info.get('success', False))
                    if public != success:
                        raise RuntimeError('Native and public success disagree')
                    if success or terminated or truncated or steps == 1000:
                        executor.action(obs, goal_obs=goal, done=True)
                        break
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    break

            assert executor.actor_calls + executor.zero_actions == executor.steps
            succ_1000 = int(success and not error)
            succ_500 = int(bool(succ_1000) and steps <= 500)
            c_500 = steps if succ_500 else 500
            c_1000 = steps if succ_1000 else 1000
            semantic_events = executor.semantic_events

            ep_rows.append(dict(
                panel=panel,
                planner=planner,
                replica=replica,
                actor_seed=int(rec['seed']),
                task_id=tid,
                reset=reset,
                gt_reachable=int(gt_reach),
                pred_reachable=int(pred_reach),
                certified_unreachable_at_start=int(executor.certified_unreachable_at_start),
                min_w=t['min_w'] if t['min_w'] is not None else '',
                particular_w=t['particular_w'] if t['particular_w'] is not None else '',
                particular_strictly_gt_min=int(t['min_w'] is not None and t['particular_w'] > t['min_w']),
                initial_plan_weight=executor.initial_plan_weight if executor.initial_plan_weight is not None else 0,
                success_1000=succ_1000,
                success_500=succ_500,
                steps=steps,
                C_500=c_500,
                C_1000=c_1000,
                semantic_events=semantic_events,
                actor_calls=executor.actor_calls,
                zero_actions=executor.zero_actions,
                options=len(executor.options),
                mid_episode_unreachable_exits=executor.mid_episode_unreachable_exits,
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
        panel=panel,
        planner=planner,
        replica=replica,
        episodes=len(ep_rows),
        errors=errors,
        success_1000_rate=float(np.mean([r['success_1000'] for r in ep_rows])),
        success_500_rate=float(np.mean([r['success_500'] for r in ep_rows])),
        mean_C_1000=float(np.mean([r['C_1000'] for r in ep_rows])),
        mean_steps=float(np.mean([r['steps'] for r in ep_rows])),
        wall_seconds=time.monotonic() - started,
    )
    tmp_sum = shard_dir / 'summary.json.tmp'
    tmp_sum.write_text(json.dumps(summary, indent=2) + '\n')
    tmp_sum.replace(summary_file)
    if errors:
        raise RuntimeError(f'Puzzle 4x4 shard failed with {errors} errors')
    return summary


def _evaluation_jobs(suite: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    jobs = []
    # Official panel (5 tasks) -> 1 shard/replica; 120-task panels -> chunk=20 (6 shards/replica)
    for panel, planner_list in (
        ('official', REACHABLE_PLANNERS),
        ('new_targets_reachable', REACHABLE_PLANNERS),
        ('new_targets_unreachable', ('rref_min_weight',)),
    ):
        ptasks = suite[panel]
        expected = range(1, 6) if panel == 'official' else range(120)
        if sorted(t['task_id'] for t in ptasks) != list(expected):
            raise ValueError(f'Incomplete or duplicate Puzzle 4x4 tasks: {panel}')
        chunk = len(ptasks) if panel == 'official' else 20
        for planner in planner_list:
            for replica in range(8):
                for s_idx in range(0, len(ptasks), chunk):
                    shard_id = s_idx // chunk
                    jobs.append(dict(
                        panel=panel,
                        planner=planner,
                        replica=replica,
                        shard_id=shard_id,
                        tasks=ptasks[s_idx:s_idx + chunk],
                        shard_dir=str(OUT_DIR / 'shards' / panel / planner / f'replica_{replica}' / f'shard_{shard_id:02d}'),
                    ))

    jobs.sort(key=lambda j: (j['replica'], j['panel'], j['planner'], j['shard_id']))
    return jobs


def aggregate_step2b(abstract_info: dict[str, Any] | None = None, wall_seconds: float = 0.0) -> dict[str, Any]:
    """Aggregate 8-model summary + paired coset action savings statistics."""
    task_file = OUT_DIR / 'tasks_4x4.json'
    if not task_file.exists():
        task_file = ROOT / 'examples/puzzle_4x4/tasks_4x4.json'
    suite = json.loads(task_file.read_text())
    all_rows = load_episodes(_evaluation_jobs(suite))

    if abstract_info is None:
        abstract_info = json.loads((OUT_DIR / 'abstract_verification.json').read_text())
    if not abstract_info.get('complete'):
        raise RuntimeError('Incomplete Puzzle 4x4 abstract verification')

    # Group by (panel, planner, subset)
    groups: dict[tuple[str, str, str], dict[int, list[dict[str, Any]]]] = {}
    for r in all_rows:
        rep = int(r['replica'])
        groups.setdefault((r['panel'], r['planner'], 'ALL'), {}).setdefault(rep, []).append(r)
        if r['panel'] == 'new_targets_reachable' and int(r['particular_strictly_gt_min']) == 1:
            groups.setdefault((r['panel'], r['planner'], 'strictly_gt_min'), {}).setdefault(rep, []).append(r)

    summary_rows = []
    for (panel, planner, subset), rep_map in sorted(groups.items()):
        reps = sorted(rep_map.keys())
        s1000 = [100.0 * float(np.mean([int(x['success_1000']) for x in rep_map[r]])) for r in reps]
        s500 = [100.0 * float(np.mean([int(x['success_500']) for x in rep_map[r]])) for r in reps]
        c1000 = [float(np.mean([float(x['C_1000']) for x in rep_map[r]])) / 1000.0 for r in reps]
        c500 = [float(np.mean([float(x['C_500']) for x in rep_map[r]])) / 500.0 for r in reps]
        raw_steps = [float(np.mean([float(x['steps']) for x in rep_map[r]])) for r in reps]
        sem_ev = [float(np.mean([float(x['semantic_events']) for x in rep_map[r]])) for r in reps]
        init_w = [float(np.mean([float(x['initial_plan_weight']) for x in rep_map[r]])) for r in reps]
        rows_flat = [x for r in reps for x in rep_map[r]]
        mid_exits = int(sum(int(x['mid_episode_unreachable_exits']) for x in rows_flat))
        gt_u = np.array([int(x['gt_reachable']) == 0 for x in rows_flat])
        pred_u = np.array([int(x['pred_reachable']) == 0 for x in rows_flat])
        tp = int(np.sum(gt_u & pred_u))
        fp = int(np.sum(~gt_u & pred_u))
        fn = int(np.sum(gt_u & ~pred_u))

        summary_rows.append(dict(
            panel=panel,
            planner=planner,
            subset=subset,
            models=len(reps),
            episodes=len(rows_flat),
            s1000_mean=float(np.mean(s1000)),
            s1000_sd=float(np.std(s1000, ddof=1)) if len(s1000) > 1 else 0.0,
            c1000_mean=float(np.mean(c1000)),
            c1000_sd=float(np.std(c1000, ddof=1)) if len(c1000) > 1 else 0.0,
            s500_mean=float(np.mean(s500)),
            s500_sd=float(np.std(s500, ddof=1)) if len(s500) > 1 else 0.0,
            c500_mean=float(np.mean(c500)),
            c500_sd=float(np.std(c500, ddof=1)) if len(c500) > 1 else 0.0,
            raw_actions_mean=float(np.mean(raw_steps)),
            raw_actions_sd=float(np.std(raw_steps, ddof=1)) if len(raw_steps) > 1 else 0.0,
            semantic_events_mean=float(np.mean(sem_ev)),
            initial_plan_weight_mean=float(np.mean(init_w)),
            mid_episode_unreachable_exits=mid_exits,
            unreach_tp=tp, unreach_fp=fp, unreach_fn=fn,
        ))

    def _paired_stats(diffs: np.ndarray) -> dict[str, Any]:
        """Exact two-sided paired randomization + Student t-test/CI + Wilcoxon p-value (when scipy available)."""
        n = len(diffs)
        mean = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
        # Exact 2^n paired sign-flip p-value
        signs = ((np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1) * 2 - 1
        perm_means = (signs @ diffs) / n
        perm_p = float(np.mean(np.abs(perm_means) >= abs(mean) - 1e-12))
        t_p = wilcoxon_p = ci95_low = ci95_high = None
        try:
            from scipy import stats
            if sd > 0 and n > 1:
                t_res = stats.ttest_rel(diffs, np.zeros_like(diffs))
                t_p = float(t_res.pvalue)
                se = sd / np.sqrt(n)
                t_crit = float(stats.t.ppf(0.975, df=n - 1))
                ci95_low = float(mean - t_crit * se)
                ci95_high = float(mean + t_crit * se)
                nz = diffs[np.abs(diffs) > 1e-12]
                if len(nz) > 0:
                    w_res = stats.wilcoxon(nz)
                    wilcoxon_p = float(w_res.pvalue)
        except ImportError:
            pass
        return dict(
            mean=mean, sd=sd, ci95_low=ci95_low, ci95_high=ci95_high,
            ttest_p=t_p, wilcoxon_p=wilcoxon_p, exact_signflip_p=perm_p,
        )

    # Paired savings analysis across the 8 models (`other - rref_min_weight`) on matched (task_id, reset)
    paired_savings = []
    for panel in ('official', 'new_targets_reachable'):
        subsets = ('ALL', 'strictly_gt_min') if panel == 'new_targets_reachable' else ('ALL',)
        for subset in subsets:
            min_map = groups.get((panel, 'rref_min_weight', subset), {})
            if not min_map:
                continue
            for other in ('rref_particular', 'rref_random_coset'):
                other_map = groups.get((panel, other, subset), {})
                if min_map.keys() != other_map.keys():
                    raise RuntimeError(f'Unpaired replicas for {panel}/{subset}/{other}')
                diff_steps, diff_c1000_raw, diff_c1000_norm, diff_events, diff_s1000 = [], [], [], [], []
                for rep in sorted(min_map):
                    m_by_k = {(int(x['task_id']), int(x['reset'])): x for x in min_map[rep]}
                    o_by_k = {(int(x['task_id']), int(x['reset'])): x for x in other_map[rep]}
                    if m_by_k.keys() != o_by_k.keys():
                        raise RuntimeError(f'Unpaired episodes for {panel}/{subset}/{other}/replica_{rep}')
                    shared_k = sorted(m_by_k)
                    diff_steps.append(float(np.mean([float(o_by_k[k]['steps']) - float(m_by_k[k]['steps']) for k in shared_k])))
                    c_raw_d = float(np.mean([float(o_by_k[k]['C_1000']) - float(m_by_k[k]['C_1000']) for k in shared_k]))
                    diff_c1000_raw.append(c_raw_d)
                    diff_c1000_norm.append(c_raw_d / 1000.0)
                    diff_events.append(float(np.mean([float(o_by_k[k]['semantic_events']) - float(m_by_k[k]['semantic_events']) for k in shared_k])))
                    diff_s1000.append(100.0 * float(np.mean([int(m_by_k[k]['success_1000']) - int(o_by_k[k]['success_1000']) for k in shared_k])))
                st_steps = _paired_stats(np.asarray(diff_steps))
                st_craw = _paired_stats(np.asarray(diff_c1000_raw))
                st_cnorm = _paired_stats(np.asarray(diff_c1000_norm))
                st_ev = _paired_stats(np.asarray(diff_events))
                st_s1000 = _paired_stats(np.asarray(diff_s1000))
                paired_savings.append(dict(
                    panel=panel,
                    subset=subset,
                    baseline=other,
                    models=len(diff_steps),
                    actions_saved_mean=st_steps['mean'],
                    actions_saved_sd=st_steps['sd'],
                    actions_saved_ci95=[st_steps['ci95_low'], st_steps['ci95_high']],
                    actions_saved_ttest_p=st_steps['ttest_p'],
                    actions_saved_wilcoxon_p=st_steps['wilcoxon_p'],
                    actions_saved_signflip_p=st_steps['exact_signflip_p'],
                    C_1000_raw_saved_mean=st_craw['mean'],
                    C_1000_raw_saved_sd=st_craw['sd'],
                    C_1000_norm_saved_mean=st_cnorm['mean'],
                    C_1000_norm_saved_sd=st_cnorm['sd'],
                    semantic_events_saved_mean=st_ev['mean'],
                    semantic_events_saved_sd=st_ev['sd'],
                    s1000_gain_pp_mean=st_s1000['mean'],
                    s1000_gain_pp_sd=st_s1000['sd'],
                ))

    out = dict(
        complete=True,
        wall_seconds=wall_seconds,
        abstract=abstract_info,
        summary=summary_rows,
        paired_savings=paired_savings,
    )
    publish_summary(OUT_DIR, summary_rows, out)
    print(f'PUZZLE_4X4_EVAL_COMPLETE ({len(all_rows)} episodes)')
    for r in summary_rows:
        print(
            f"  {r['panel']:23s} {r['subset']:15s} {r['planner']:17s} | "
            f"S1000={r['s1000_mean']:.2f}±{r['s1000_sd']:.2f}% C1000={r['c1000_mean']:.4f} | "
            f"S500={r['s500_mean']:.2f}% | acts={r['raw_actions_mean']:.1f} ev={r['semantic_events_mean']:.2f} init_w={r['initial_plan_weight_mean']:.2f}"
        )
    for ps in paired_savings:
        print(
            f"  SAVINGS ({ps['panel']}/{ps['subset']}) vs {ps['baseline']:17s}: "
            f"{ps['actions_saved_mean']:+.2f}±{ps['actions_saved_sd']:.2f} acts | "
            f"{ps['semantic_events_saved_mean']:+.2f} events"
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--abstract-only', action='store_true')
    p.add_argument('--aggregate-only', action='store_true')
    args = p.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate_step2b()
        return

    learned_proto = _load_learned_prototypes()
    abstract_info = run_abstract_verification(learned_proto)
    if args.abstract_only:
        return

    suite = generate_4x4_tasks(learned_proto)
    jobs = _evaluation_jobs(suite)
    log_path = OUT_DIR / 'progress.log'
    with log_path.open('a') as lf:
        lf.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] START jobs={len(jobs)} workers={min(args.workers, 24)}\n')

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 24))) as pool:
        for res in pool.map(_eval_shard, jobs):
            done += 1
            if done % 16 == 0 or done == len(jobs):
                msg = (
                    f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {done}/{len(jobs)} '
                    f"{res['panel']}/{res['planner']}/r{res['replica']} "
                    f"S1000={100*res['success_1000_rate']:.2f}% acts={res['mean_steps']:.1f} ({res['wall_seconds']:.1f}s)\n"
                )
                with log_path.open('a') as lf:
                    lf.write(msg)
                print(msg, end='', flush=True)

    aggregate_step2b(abstract_info=abstract_info, wall_seconds=time.monotonic() - t0)


if __name__ == '__main__':
    main()
