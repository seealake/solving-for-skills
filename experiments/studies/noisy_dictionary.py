#!/usr/bin/env python3
"""Recover effects, train local actors, and evaluate Puzzle using noisy data only."""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VENDORED_ORS = ROOT / 'third_party/occupancy_reward_shaping'
IMPLS = VENDORED_ORS / 'impls'
for _p in (ROOT, VENDORED_ORS, IMPLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.puzzle_evaluation_config import ACTOR_STEPS, PANELS, seed as sops_seed
from experiments.puzzle_execution import (
    ExperimentalController,
    bits,
    gf2_inverse,
    make_env,
    semantic_progress,
)
def extract_events(raw: dict[str, Any], n: int):
    """Extract all consecutive semantic bit transitions inside episodes."""
    terminals = np.asarray(raw['terminals'], bool)
    ends = np.flatnonzero(terminals)
    starts = np.r_[0, ends[:-1] + 1]
    obs = raw['observations']
    pairs = obs[:, 19:].reshape(len(obs), n, 4)[:, :, :2]
    if (not np.all(np.isfinite(pairs))
            or not np.all(np.abs(pairs.sum(axis=2) - 1) <= 1e-5)
            or not np.all(np.abs(pairs[:, :, 0] - pairs[:, :, 1]) >= 0.5)):
        raise ValueError('Raw public semantics failed decoding')
    decoded = np.argmax(pairs, axis=2).astype(np.uint8)
    delta = decoded[:-1] ^ decoded[1:]
    transitions = np.flatnonzero(np.any(delta, axis=1) & ~terminals[:-1])
    effect = delta[transitions].copy()
    trajectory = np.searchsorted(ends, transitions)
    previous = np.r_[-1, transitions[:-1]]
    different = np.r_[True, trajectory[1:] != trajectory[:-1]]
    previous[different] = starts[trajectory[different]] - 1
    gap = transitions - previous
    window = np.maximum(previous + 1, transitions - 47)
    return dict(
        transition_index=transitions,
        trajectory_id=trajectory,
        window_start=window,
        gap=gap,
        effect=effect,
    ), starts, ends

from experiments.studies import OGBENCH_DIR
from experiments.studies.shard_utils import RESETS, read_episode_grid

OUT_DIR = ROOT / 'results/studies/noisy_dictionary'
SOPS_DIR = ROOT / 'examples/puzzle_evaluation'

ENV_SPECS = {
    'puzzle_4x5': ('puzzle-4x5-noisy-v0', 20),
    'puzzle_4x6': ('puzzle-4x6-noisy-v0', 24),
}
SPLIT_SEEDS = [20260928] + list(range(20261101, 20261110))

def fit_windows(ev: dict, labels: np.ndarray, fit_mask: np.ndarray, n: int) -> dict:
    """Keep the original event order within each effect, excluding composite events."""
    idx = np.flatnonzero(fit_mask & (labels >= 0))
    idx = idx[np.argsort(labels[idx], kind='stable')]
    counts = np.bincount(labels[idx], minlength=n)
    if not np.all(counts):
        raise ValueError('An effect has no local-actor training examples')
    return dict(transition_index=ev['transition_index'][idx], window_start=ev['window_start'][idx],
                true_label=labels[idx], effect_offsets=np.r_[0, counts.cumsum()])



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


def recover_filtered_dictionary(
    raw: dict[str, np.ndarray],
    ev: dict[str, np.ndarray],
    ends: np.ndarray,
    n: int,
    split_seed: int,
    min_count: int = 10,
    min_rel_freq: float = 0.001,
    collect_windows: bool = False,
) -> dict[str, Any]:
    """Recover full-rank GF(2) dictionary solely from noisy trajectory partitions with frequency filtering."""
    rng = np.random.default_rng(int(split_seed))
    n_traj = int(len(ends))
    perm = rng.permutation(n_traj)
    a = int(n_traj * 0.1)
    b = int(n_traj * 0.6)
    roles = {
        'dictionary_0': perm[:a],
        'dictionary_1': perm[a:2 * a],
        'fit': perm[2 * a:2 * a + b],
        'guard': perm[2 * a + b:],
    }
    masks = {r: np.isin(ev['trajectory_id'], ids) for r, ids in roles.items()}

    filtered_sets = {}
    fold_stats = {}
    for r in ('dictionary_0', 'dictionary_1'):
        eff = ev['effect'][masks[r]]
        uniq, cnts = np.unique(eff, axis=0, return_counts=True)
        total = int(len(eff))
        keep = (cnts >= min_count) & ((cnts / max(total, 1)) >= min_rel_freq)
        kept = uniq[keep]
        dropped = uniq[~keep]
        dropped_cnts = cnts[~keep]
        filtered_sets[r] = kept
        fold_stats[r] = {
            'total_events': total,
            'raw_unique_deltas': int(len(uniq)),
            'kept_unique_deltas': int(len(kept)),
            'min_kept_count': int(cnts[keep].min()) if keep.any() else 0,
            'min_kept_rel_freq': float((cnts[keep] / max(total, 1)).min()) if keep.any() else 0.0,
            'dropped_event_count': int(dropped_cnts.sum()),
            'dropped_unique_deltas': int(len(dropped)),
            'dropped_weights_vs_n': [],
        }

    # Check fold agreement using sorted rows (already sorted by np.unique)
    folds_equal = bool(np.array_equal(filtered_sets['dictionary_0'], filtered_sets['dictionary_1']))
    prototypes = filtered_sets['dictionary_0']
    proto_count_ok = bool(len(prototypes) == n)
    try:
        inverse = gf2_inverse(prototypes.T) if proto_count_ok else None
        full_rank = inverse is not None
    except ValueError:
        inverse = None
        full_rank = False

    if full_rank and inverse is not None:
        # Audit rare filtered-out events across all 4 folds
        codebook = {tuple(p): i for i, p in enumerate(prototypes.tolist())}
        all_labels = np.array([codebook.get(tuple(e), -1) for e in ev['effect'].tolist()], dtype=np.int32)
        extra_events_audit: dict[str, Any] = {}
        for r in ('dictionary_0', 'dictionary_1', 'fit', 'guard'):
            m = masks[r]
            extra_mask = m & (all_labels < 0)
            extra_deltas = ev['effect'][extra_mask]
            coord_weights = [int(((inverse @ d) & 1).sum()) for d in extra_deltas]
            extra_events_audit[r] = {
                'total_events': int(m.sum()),
                'extra_event_count': int(extra_mask.sum()),
                'extra_event_rate': float(extra_mask.sum() / max(int(m.sum()), 1)),
                'coordinate_weights': coord_weights,
            }
        # 48-step gap coverage on design (d0 | d1 | fit)
        design = masks['dictionary_0'] | masks['dictionary_1'] | masks['fit']
        cov = []
        for k in range(n):
            gaps = ev['gap'][design & (all_labels == k)]
            cov.append(float(np.mean(gaps <= 48)) if len(gaps) else 0.0)
        # Pure-noisy contact centers on fit
        centers = []
        for k in range(n):
            idx = ev['transition_index'][masks['fit'] & (all_labels == k)]
            c = (raw['observations'][idx + 1, 12:15] / 10.0 + np.array([0.425, 0.0, 0.0])).mean(axis=0)
            centers.append(c.tolist())
    else:
        extra_events_audit = {}
        cov = []
        centers = []

    return {
        'windows': fit_windows(ev, all_labels, masks['fit'], n) if collect_windows and full_rank else None,
        'split_seed': split_seed,
        'folds_equal': folds_equal,
        'prototype_count_equals_n': proto_count_ok,
        'full_rank_gf2': full_rank,
        'prototypes': prototypes,
        'inverse': inverse,
        'centers': np.asarray(centers, dtype=np.float64) if len(centers) else None,
        'fold_stats': fold_stats,
        'extra_events_audit': extra_events_audit,
        'min_48step_coverage': float(min(cov)) if cov else 0.0,
        'median_48step_coverage': float(np.median(cov)) if cov else 0.0,
    }


def run_part_a_recovery(force: bool = False) -> dict[str, Any]:
    """Recover GF(2) dictionaries from official noisy datasets across 10 splits with zero play data."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_file = OUT_DIR / 'recovery_summary.json'
    if summary_file.exists() and not force:
        if all((OUT_DIR / 'dicts' / f'{env}{suffix}.npz').is_file()
               for env in ENV_SPECS for suffix in ('', '_fit')):
            return json.loads(summary_file.read_text())

    out_envs: dict[str, Any] = {}
    for env_key, (ds_name, n) in ENV_SPECS.items():
        ds_path = OGBENCH_DIR / f'{ds_name}.npz'
        with np.load(ds_path) as z:
            raw = {k: z[k] for k in ('observations', 'terminals')}
        ev, starts, ends = extract_events(raw, n)
        total_events = int(len(ev['transition_index']))

        split_rows = []
        primary_res = None
        for idx, s in enumerate(SPLIT_SEEDS):
            res = recover_filtered_dictionary(raw, ev, ends, n, split_seed=s, min_count=10, min_rel_freq=0.001,
                                              collect_windows=(idx == 0))
            assert res['folds_equal'] and res['prototype_count_equals_n'] and res['full_rank_gf2'], (env_key, s)
            if idx == 0:
                primary_res = res

                dict_out = OUT_DIR / 'dicts' / f'{env_key}.npz'
                dict_out.parent.mkdir(parents=True, exist_ok=True)
                tmp = dict_out.with_name(dict_out.name + f'.{os.getpid()}.tmp.npz')
                np.savez_compressed(tmp, prototypes=res['prototypes'], inverse=res['inverse'], centers=res['centers'])
                os.replace(tmp, dict_out)
                fit_file = dict_out.with_name(f'{env_key}_fit.npz')
                np.savez_compressed(tmp, **res['windows'])
                os.replace(tmp, fit_file)

            # Assert set equality across all 10 splits with primary split
            assert {tuple(r) for r in res['prototypes'].tolist()} == {tuple(r) for r in primary_res['prototypes'].tolist()}
            split_rows.append({
                'split_seed': s,
                'full_rank': res['full_rank_gf2'],
                'min_48step_coverage': res['min_48step_coverage'],
                'median_48step_coverage': res['median_48step_coverage'],
                'extra_events_total': sum(v['extra_event_count'] for v in res['extra_events_audit'].values()),
                'extra_events_fit_guard': (res['extra_events_audit']['fit']['extra_event_count'] +
                                           res['extra_events_audit']['guard']['extra_event_count']),
            })

        # Threshold sensitivity sweep on seed 20260928
        tau_sweep = {}
        for tau in (0.0005, 0.001, 0.005, 0.01):
            tr = recover_filtered_dictionary(raw, ev, ends, n, split_seed=20260928, min_count=10, min_rel_freq=tau)
            tau_sweep[str(tau)] = {
                'folds_equal': tr['folds_equal'],
                'n_prototypes': int(len(tr['prototypes'])),
                'full_rank_gf2': tr['full_rank_gf2'],
                'matches_primary': bool({tuple(r) for r in tr['prototypes'].tolist()} == {tuple(r) for r in primary_res['prototypes'].tolist()}),
            }
            assert tau_sweep[str(tau)]['full_rank_gf2'] and tau_sweep[str(tau)]['matches_primary']

        fit_guard_tot = (primary_res['extra_events_audit']['fit']['total_events'] +
                         primary_res['extra_events_audit']['guard']['total_events'])
        fit_guard_ext = (primary_res['extra_events_audit']['fit']['extra_event_count'] +
                         primary_res['extra_events_audit']['guard']['extra_event_count'])
        all_ext_weights = [
            w for v in primary_res['extra_events_audit'].values() for w in v['coordinate_weights']
        ]
        out_envs[env_key] = {
            'dataset': str(ds_path),
            'n_buttons': n,
            'trajectories': int(len(ends)),
            'total_events': total_events,
            'splits_tested': len(SPLIT_SEEDS),
            'exact_full_rank_splits': sum(1 for r in split_rows if r['full_rank']),
            'fit_events_used': len(primary_res['windows']['true_label']),
            'primary_split_20260928': {
                'fold_stats': primary_res['fold_stats'],
                'extra_events_audit': primary_res['extra_events_audit'],
                'fit_guard_total_events': fit_guard_tot,
                'fit_guard_extra_events': fit_guard_ext,
                'fit_guard_extra_rate_pct': float(100.0 * fit_guard_ext / fit_guard_tot),
                'all_extra_events_weight2_count': sum(1 for w in all_ext_weights if w == 2),
                'all_extra_events_count': len(all_ext_weights),
                'min_48step_coverage': primary_res['min_48step_coverage'],
                'median_48step_coverage': primary_res['median_48step_coverage'],
            },
            'tau_sensitivity': tau_sweep,
            'splits_coverage_min': float(min(r['min_48step_coverage'] for r in split_rows)),
            'splits_coverage_max': float(max(r['min_48step_coverage'] for r in split_rows)),
        }

    report = {'complete': True, 'environments': out_envs}
    atomic_write_json(summary_file, report)
    return report


def _actor_path(env_key: str, replica: int) -> Path:
    return OUT_DIR / 'actors' / env_key / f'replica_{replica}' / f'actor_{ACTOR_STEPS}.pkl.gz'


def train_noisy_actor(env_key: str, replica: int) -> Path:
    """Train on the primary noisy split using the paired actor-study seeds."""
    from experiments.puzzle_train import fit_windows as fit_actor

    target = _actor_path(env_key, replica)
    if target.exists():
        load_noisy_actor(env_key, replica)
        return target
    cfg = json.loads((ROOT / 'experiments/puzzle_actor_config.json').read_text())
    if cfg['steps'] != ACTOR_STEPS:
        raise ValueError('Actor update budget differs from the paired study')
    dataset = OGBENCH_DIR / f'{ENV_SPECS[env_key][0]}.npz'
    with np.load(OUT_DIR / 'dicts' / f'{env_key}.npz') as data:
        prototypes = data['prototypes'].astype(np.float32)
    with np.load(OUT_DIR / 'dicts' / f'{env_key}_fit.npz') as data:
        windows = [data[k] for k in ('transition_index', 'window_start', 'true_label', 'effect_offsets')]
    # Full actor-only fraction uses seed axis 200 and sampler axis 1200.
    seed = sops_seed('training', env_key, model=replica, axis=200)
    sampling_seed = sops_seed('training', env_key, model=replica, axis=1200)
    with np.load(dataset) as data:
        model = fit_actor(data['observations'], data['actions'], prototypes, *windows,
                          'canonical', cfg, seed, sampling_seed)
    payload = dict(actor_seed=seed, sampling_seed=sampling_seed, spec=model['spec'],
                   actor_state=model['actor'], updates=model['update_count'],
                   training_dataset=dataset.name, prototypes=prototypes)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        with gzip.open(staged, 'wb') as f:
            pickle.dump(payload, f, protocol=5)
        staged.replace(target)
    return target


def load_noisy_actor(env_key: str, replica: int):
    import flax
    from utils.effect_actor import ActorSpec, create_extension, deterministic_actions

    actor_path = _actor_path(env_key, replica)
    if not actor_path.is_file():
        raise FileNotFoundError(f'Missing {actor_path}. Run noisy_dictionary train for this board and replica.')
    with gzip.open(actor_path, 'rb') as f:
        saved = pickle.load(f)
    if (saved['updates'] != ACTOR_STEPS or saved['training_dataset'] != f'{ENV_SPECS[env_key][0]}.npz'
            or saved['actor_seed'] != sops_seed('training', env_key, model=replica, axis=200)
            or saved['sampling_seed'] != sops_seed('training', env_key, model=replica, axis=1200)):
        raise ValueError(f'Incompatible noisy actor: {actor_path}')
    with np.load(OUT_DIR / 'dicts' / f'{env_key}.npz') as data:
        np.testing.assert_array_equal(saved['prototypes'], data['prototypes'])
    spec_dict = dict(saved['spec'])
    spec_dict['hidden_dims'] = tuple(spec_dict['hidden_dims'])
    state = create_extension(int(saved['actor_seed']), ActorSpec(**spec_dict), 'canonical')
    state.actor = flax.serialization.from_state_dict(state.actor, saved['actor_state'])

    def actor_fn(obs, effect):
        return deterministic_actions(state, np.asarray(obs, np.float32)[None, :], np.asarray(effect, np.float32)[None, :])[0]

    return actor_fn, saved, hashlib.sha256(actor_path.read_bytes()).hexdigest()


def _panel_tasks(env_key: str, panel: str):
    path = SOPS_DIR / 'tasks' / env_key / 'variant_0/tasks.json'
    return [t for t in json.loads(path.read_text()) if t['panel'] == panel]


def _cached_rows(path: Path, env_key: str, panel: str, replica: int, tasks: list[dict]):
    if not path.is_file():
        return None
    digest = hashlib.sha256(_actor_path(env_key, replica).read_bytes()).hexdigest()[:12]
    return read_episode_grid(
        path, [t['task'] for t in tasks], environment=env_key, panel=panel, replica=replica,
        actor_sha256=digest, base_calls_while_unresolved=0, base_actions=0,
    )


def run_eval_shard(env_key: str, panel: str, replica: int, force: bool = False) -> str:
    """Evaluate 1 noisy env x 1 panel x 1 noisy actor with pure-noisy dictionary & ZERO play ORS parent."""
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')

    shard_path = OUT_DIR / 'shards' / f'{env_key}_{panel}_r{replica}.csv.gz'
    tasks = _panel_tasks(env_key, panel)
    if not force and _cached_rows(shard_path, env_key, panel, replica, tasks) is not None:
        return str(shard_path)

    _, n = ENV_SPECS[env_key]
    with np.load(OUT_DIR / 'dicts' / f'{env_key}.npz') as dict_npz:
        prototypes = np.asarray(dict_npz['prototypes'], dtype=np.uint8)
        inverse = np.asarray(dict_npz['inverse'], dtype=np.uint8)
        centers = np.asarray(dict_npz['centers'], dtype=np.float64)

    actor_fn, _, actor_sha = load_noisy_actor(env_key, replica)
    env = make_env(env_key, 0)

    # Guardrail: NO play ORS checkpoint is ever loaded; base_fn emits zero actions ONLY when rank == 0
    ep_ors_unresolved = 0

    def zero_base(obs, goal):
        nonlocal ep_ors_unresolved
        b = bits(obs, n)
        g = bits(goal, n)
        if np.any((inverse @ (b ^ g)) & 1):
            ep_ors_unresolved += 1
            raise AssertionError('Fallback called base policy while goal was unresolved!')
        return np.zeros(5, dtype=np.float32)

    rows: list[dict[str, Any]] = []
    try:
        for task in tasks:
            t_id = int(task['task'])
            ref_path = SOPS_DIR / 'resets' / env_key / 'variant_0' / panel / f'task_{t_id:03d}.npz'
            with np.load(ref_path) as d:
                ref_reset_seeds = d['reset_seeds']
                ref_action_seeds = d['action_seeds']
                ref_obs = d['observations']
                ref_goals = d['goals']

            for reset in range(RESETS):
                ep_ors_unresolved = 0
                rs = int(ref_reset_seeds[reset])
                ac = int(ref_action_seeds[reset])
                env.action_space.seed(ac)
                obs, info = env.reset(
                    seed=rs,
                    options={'task_info': {k: np.asarray(task[k], np.uint8) for k in ('init_button_states', 'goal_button_states')}},
                )
                obs = np.asarray(obs, dtype=np.float32)
                goal = np.asarray(info['goal'], dtype=np.float32)
                assert np.array_equal(obs, ref_obs[reset]) and np.array_equal(goal, ref_goals[reset])

                cursor = int(np.random.default_rng(
                    sops_seed('cursor', env_key, variant=0, panel=PANELS[panel], task=t_id, reset=reset)
                ).integers(n))
                schedule_seed = sops_seed('scheduling', env_key, variant=0, panel=PANELS[panel],
                                          method=23, model=replica, task=t_id, reset=reset)
                ctrl = ExperimentalController(
                    actor_fn, prototypes, inverse,
                    method='zero_timeout_fallback',
                    initial_cursor=cursor,
                    horizon=48,
                    rng=np.random.default_rng(schedule_seed),
                    centers=centers,
                )

                official = False
                first_success = None
                for step in range(1000):
                    action = ctrl.step(obs, goal, zero_base, done=False)
                    obs, _, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
                    obs = np.asarray(obs, dtype=np.float32)
                    official = bool(info.get('success', False))
                    if official and first_success is None:
                        first_success = step + 1
                    if terminated or truncated:
                        ctrl.step(obs, goal, zero_base, done=True)
                        break

                steps = first_success if first_success is not None else 1000
                timeouts = sum(1 for inv in ctrl.invocations if inv.termination == 'timeout')
                rows.append({
                    'environment': env_key,
                    'panel': panel,
                    'replica': replica,
                    'actor_sha256': actor_sha[:12],
                    'task': t_id,
                    'rank': int(task['rank']),
                    'reset': reset,
                    'official_success': int(official),
                    'C_H': steps if official else 1000,
                    'actions': ctrl.steps,
                    'actor_calls': ctrl.actor_actions,
                    'zero_actions': ctrl.zero_actions,
                    'base_calls_while_unresolved': ep_ors_unresolved,
                    'base_actions': ctrl.base_actions,
                    'option_invocations': len(ctrl.invocations),
                    'timeouts': timeouts,
                    'error': '',
                })
                assert ep_ors_unresolved == 0 and ctrl.base_actions == 0
    finally:
        env.close()

    assert len(rows) == len(tasks) * RESETS
    atomic_write_csv_gz(shard_path, rows, list(rows[0].keys()))
    return str(shard_path)


def summarize_results() -> dict[str, Any]:
    recovery = run_part_a_recovery(force=False)

    eval_tables = []
    total_eps = 0
    for env_key in ('puzzle_4x5', 'puzzle_4x6'):
        for panel in ('official', 'new_targets'):
            tasks = _panel_tasks(env_key, panel)
            per_m_s, per_m_ch, per_m_zero, per_m_to = [], [], [], []
            panel_eps = 0
            for r in range(8):
                sp = OUT_DIR / 'shards' / f'{env_key}_{panel}_r{r}.csv.gz'
                rows = _cached_rows(sp, env_key, panel, r, tasks)
                if rows is None:
                    raise RuntimeError(f'Missing, stale or incomplete noisy evaluation: {sp}')
                per_m_s.append(100.0 * float(np.mean([int(x['official_success']) for x in rows])))
                per_m_ch.append(float(np.mean([float(x['C_H']) for x in rows])))
                per_m_zero.append(float(np.mean([int(x['zero_actions']) for x in rows])))
                per_m_to.append(float(np.mean([int(x['timeouts']) for x in rows])))
                panel_eps += len(rows)
            total_eps += panel_eps
            eval_tables.append({
                'environment': env_key,
                'panel': panel,
                'models': 8,
                'episodes': panel_eps,
                'S_mean': float(np.mean(per_m_s)),
                'S_sd': float(np.std(per_m_s, ddof=1)),
                'C_H_mean': float(np.mean(per_m_ch)),
                'C_H_sd': float(np.std(per_m_ch, ddof=1)),
                'C_H_over_H_mean': float(np.mean(per_m_ch) / 1000.0),
                'mean_zero_actions': float(np.mean(per_m_zero)),
                'mean_timeouts': float(np.mean(per_m_to)),
                'per_model_S': per_m_s,
                'per_model_C_H': per_m_ch,
            })

    assert total_eps == 40000
    csv_path = OUT_DIR / 'summary.csv'
    csv_rows = [{k: row[k] for k in ('environment', 'panel', 'models', 'episodes', 'S_mean', 'S_sd', 'C_H_mean', 'C_H_sd', 'C_H_over_H_mean', 'mean_zero_actions', 'mean_timeouts')}
                for row in eval_tables]
    csv_tmp = OUT_DIR / f'summary.csv.{os.getpid()}.tmp'
    with csv_tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    os.replace(csv_tmp, csv_path)

    res = {
        'complete': True,
        'errors': 0,
        'total_episodes': total_eps,
        'dictionary_recovery': recovery,
        'closed_loop_eval': eval_tables,
    }
    atomic_write_json(OUT_DIR / 'summary.json', res)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', nargs='?', default='run', choices=('recover', 'train', 'worker', 'run', 'summarize'))
    p.add_argument('--environment', choices=list(ENV_SPECS.keys()))
    p.add_argument('--panel', choices=('official', 'new_targets'))
    p.add_argument('--replica', type=int, choices=range(8))
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    if args.command == 'recover':
        rep = run_part_a_recovery(force=args.force)
        print(json.dumps(rep, indent=2))
    elif args.command == 'train':
        if not args.environment or args.replica is None:
            p.error('train requires --environment and --replica')
        print(train_noisy_actor(args.environment, args.replica))
    elif args.command == 'worker':
        assert args.environment and args.panel and args.replica is not None
        print(run_eval_shard(args.environment, args.panel, args.replica, force=args.force), flush=True)
    elif args.command == 'summarize':
        res = summarize_results()
        print(json.dumps({'complete': res['complete'], 'total_episodes': res['total_episodes'],
                          'closed_loop_eval': res['closed_loop_eval']}, indent=2))
    else:
        t0 = time.monotonic()
        run_part_a_recovery(force=args.force)
        # Prioritize new_targets (2400 eps each) ahead of official (100 eps each) for optimal load balance
        jobs = [
            (env_key, panel, r)
            for panel in ('new_targets', 'official')
            for env_key in ('puzzle_4x6', 'puzzle_4x5')
            for r in range(8)
        ]
        workers = max(1, min(args.workers, len(jobs), 24))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_eval_shard, env_key, panel, r, args.force) for env_key, panel, r in jobs]
            done = 0
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 8 == 0 or done == len(futs):
                    print(f'[noisy_dictionary] {done}/{len(futs)} shards done ({time.monotonic() - t0:.1f}s)', flush=True)
        res = summarize_results()
        print(f'[noisy_dictionary COMPLETE] {res["total_episodes"]} eps in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
