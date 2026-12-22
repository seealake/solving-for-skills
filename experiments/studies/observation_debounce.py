#!/usr/bin/env python3
"""Appendix D.4: Deployment-time observation noise debouncing (w=3 frame persistence confirmation)
under both i.i.d. bit-flip (p=0.01) and temporally correlated stationary burst bit-flip noise
(L in {2, 3, 5}, matched marginal rate p=0.01) on Puzzle 4x6 `new_targets` (120 tasks x 20 resets x 8 actors).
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
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
VENDORED_ORS = ROOT / 'third_party/occupancy_reward_shaping'
IMPLS = VENDORED_ORS / 'impls'
for _p in (ROOT, VENDORED_ORS, IMPLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.puzzle_evaluation_config import METHODS, PANELS, seed as sops_seed
from experiments.puzzle_execution import ExperimentalController, bits, make_env
from experiments.studies.puzzle_planning_eval import load_dictionary
from experiments.studies.shard_utils import read_episode_grid
from experiments.studies.puzzle_drop_columns import (
    load_4x6_new_targets,
    load_paired_ors_policy,
)

def load_local_actor(replica: int):
    """Load the canonical Puzzle 4x6 local actor trained by `experiments.puzzle_train`."""
    from experiments.studies.puzzle_planning_eval import load_canonical_actor
    actor, rec = load_canonical_actor(replica)
    return actor, int(rec['seed'])

OUT_DIR = ROOT / 'results/studies/observation_debounce'
SOPS_DIR = ROOT / 'examples/puzzle_evaluation'
N_BUTTONS = 24
MARGINAL_P = 0.01

CONDITIONS: list[dict[str, Any]] = [
    {'name': 'clean__full__w3', 'noise': 'clean', 'burst_L': 0, 'method': 'full', 'window': 3},
    {'name': 'iid_p0.01__full__w1', 'noise': 'iid', 'burst_L': 1, 'method': 'full', 'window': 1},
    {'name': 'iid_p0.01__full__w3', 'noise': 'iid', 'burst_L': 1, 'method': 'full', 'window': 3},
    {'name': 'iid_p0.01__B4__w1', 'noise': 'iid', 'burst_L': 1, 'method': 'B4', 'window': 1},
    {'name': 'iid_p0.01__B4__w3', 'noise': 'iid', 'burst_L': 1, 'method': 'B4', 'window': 3},
    {'name': 'burst_L2__full__w1', 'noise': 'burst', 'burst_L': 2, 'method': 'full', 'window': 1},
    {'name': 'burst_L2__full__w3', 'noise': 'burst', 'burst_L': 2, 'method': 'full', 'window': 3},
    {'name': 'burst_L3__full__w1', 'noise': 'burst', 'burst_L': 3, 'method': 'full', 'window': 1},
    {'name': 'burst_L3__full__w3', 'noise': 'burst', 'burst_L': 3, 'method': 'full', 'window': 3},
    {'name': 'burst_L5__full__w1', 'noise': 'burst', 'burst_L': 5, 'method': 'full', 'window': 1},
    {'name': 'burst_L5__full__w3', 'noise': 'burst', 'burst_L': 5, 'method': 'full', 'window': 3},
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


def generate_flip_mask(noise_type: str, burst_L: int, task_id: int, reset: int, n_steps: int = 1001, n: int = N_BUTTONS) -> np.ndarray:
    """Generate deterministic boolean flip mask (n_steps, n) with exact stationary marginal flip rate p=0.01."""
    if noise_type == 'clean':
        return np.zeros((n_steps, n), dtype=bool)
    if noise_type == 'iid':
        # Preserve the original observation-noise random stream.
        perturb_seed = sops_seed(
            'perturbation', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'],
            task=task_id, reset=reset, axis=1,
        )
        rng = np.random.default_rng(perturb_seed)
        uniform = rng.random((1001, n))
        return uniform[:n_steps] < MARGINAL_P

    assert noise_type == 'burst' and burst_L >= 2
    # Stationary renewal burst process of fixed run length L with marginal occupancy p=0.01:
    # r_L = p / (L * (1 - p) + p)
    p = MARGINAL_P
    r_init = p / (burst_L * (1.0 - p) + p)
    perturb_seed = sops_seed(
        'perturbation', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'],
        task=task_id, reset=reset, axis=10 + int(burst_L),
    )
    rng = np.random.default_rng(perturb_seed)
    mask = np.zeros((n_steps, n), dtype=bool)
    # Stationary initialization at t=0
    active_t0 = rng.random(n) < p
    rem = np.where(active_t0, rng.integers(1, burst_L + 1, size=n), 0).astype(np.int32)
    mask[0] = active_t0
    rem = np.maximum(rem - 1, 0)
    u = rng.random((n_steps, n))
    for t in range(1, n_steps):
        cont = rem > 0
        start_new = (~cont) & (u[t] < r_init)
        mask[t] = cont | start_new
        rem = np.where(cont, rem - 1, np.where(start_new, burst_L - 1, 0))
    return mask


def apply_flip_mask(obs: np.ndarray, flip_row: np.ndarray, n: int = N_BUTTONS) -> np.ndarray:
    """Flip the selected bits by swapping their one-hot observation pairs."""
    flip_mask = np.asarray(flip_row, dtype=bool)
    if not np.any(flip_mask):
        return obs
    val = obs.copy()
    pairs = val[19:].reshape(n, 4)
    pairs[flip_mask, :2] = pairs[flip_mask, :2][:, ::-1]
    return val


def write_bits_to_obs(obs: np.ndarray, bit_vec: np.ndarray, n: int = N_BUTTONS) -> np.ndarray:
    """Write confirmed semantic bits back into public observation using canonical one-hot polarity.

    Verified against bits(): bit 0 -> [1.0, 0.0], bit 1 -> [0.0, 1.0].
    """
    val = obs.copy()
    b = np.asarray(bit_vec, dtype=np.float32)
    pairs = val[19:].reshape(n, 4)
    pairs[:, 0] = 1.0 - b
    pairs[:, 1] = b
    return val


class CausalBitDebouncer:
    """Causal per-bit w-frame persistence confirmation debouncer (zero clean-bit leakage)."""

    def __init__(self, window: int, n: int = N_BUTTONS):
        self.window = int(window)
        self.n = int(n)
        self.confirmed: np.ndarray | None = None
        self.streak = np.zeros(self.n, dtype=np.int32)
        self.confirm_count = 0

    def filter_obs(self, noisy_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.window <= 1:
            seen = bits(noisy_obs, self.n)
            self.confirmed = seen.copy()
            return noisy_obs, seen
        seen = bits(noisy_obs, self.n)
        if self.confirmed is None:
            self.confirmed = seen.copy()
            self.streak.fill(0)
        else:
            diff = (seen != self.confirmed)
            self.streak = np.where(diff, self.streak + 1, 0)
            confirm = (self.streak >= self.window)
            if np.any(confirm):
                self.confirmed = self.confirmed ^ confirm.astype(np.uint8)
                self.streak[confirm] = 0
                self.confirm_count += int(confirm.sum())
        filtered_obs = write_bits_to_obs(noisy_obs, self.confirmed, self.n)
        return filtered_obs, self.confirmed.copy()


def _cached_rows(path: Path, cond: dict, replica: int, zero_fallback: bool):
    return read_episode_grid(
        path, range(120), condition=cond['name'], method=cond['method'], replica=replica,
        window=cond['window'], fallback='zero' if zero_fallback else 'ors',
    )


def run_eval_shard(
    condition_name: str,
    replica: int,
    force: bool = False,
    *,
    zero_timeout_fallback: bool = False,
) -> str:
    """Evaluate 1 condition x 1 replica across all 120 Puzzle 4x6 `new_targets` x 20 resets = 2,400 episodes."""
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')

    cond = next(c for c in CONDITIONS if c['name'] == condition_name)
    method_name = cond['method']
    window = int(cond['window'])
    noise_type = cond['noise']
    burst_L = int(cond['burst_L'])

    suffix = '__zero_fallback' if zero_timeout_fallback else ''
    shard_path = OUT_DIR / 'shards' / f'{condition_name}{suffix}_r{replica}.csv.gz'
    if not force and _cached_rows(shard_path, cond, replica, zero_timeout_fallback) is not None:
        return str(shard_path)

    proto, inv = load_dictionary()
    with open(ROOT / 'examples/puzzle_4x6_contacts/contact_centers.csv') as cf:
        centers = np.array([[float(r[k]) for k in ('x', 'y', 'z')] for r in csv.DictReader(cf)], dtype=np.float64)

    tasks = load_4x6_new_targets()
    actor_model, _ = load_local_actor(replica)
    env = make_env('puzzle_4x6', 0)

    def actor_fn(obs, eff):
        return np.asarray(
            actor_model.actions(np.asarray(obs, np.float32)[None, :], np.asarray(eff, np.float32)[None, :])[0],
            dtype=np.float32,
        )

    rows: list[dict[str, Any]] = []
    try:
        ors_sample = None if zero_timeout_fallback else load_paired_ors_policy(replica, env)[0].sample_actions
        for task in tasks:
            t_id = int(task['task_id'])
            ref_path = SOPS_DIR / 'resets/puzzle_4x6/variant_0/new_targets' / f'task_{t_id:03d}.npz'
            with np.load(ref_path) as d:
                ref_reset_seeds = d['reset_seeds']
                ref_action_seeds = d['action_seeds']
                ref_obs = d['observations']
                ref_goals = d['goals']

            for reset in range(20):
                rs = int(ref_reset_seeds[reset])
                ac = int(ref_action_seeds[reset])
                env.action_space.seed(ac)
                obs, info = env.reset(
                    seed=rs,
                    options={'task_info': {'init_button_states': task['init_bits'], 'goal_button_states': task['goal_bits']}},
                )
                obs = np.asarray(obs, dtype=np.float32)
                goal = np.asarray(info['goal'], dtype=np.float32)
                assert np.array_equal(obs, ref_obs[reset]) and np.array_equal(goal, ref_goals[reset])

                cursor = int(np.random.default_rng(
                    sops_seed('cursor', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'], task=t_id, reset=reset)
                ).integers(N_BUTTONS))
                schedule_seed = sops_seed('scheduling', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'],
                                          method=METHODS.index(method_name), model=replica, task=t_id, reset=reset)

                ctrl = ExperimentalController(
                    actor_fn, proto, inv, method=method_name, initial_cursor=cursor,
                    horizon=48, rng=np.random.default_rng(schedule_seed), centers=centers,
                    zero_fallback=zero_timeout_fallback,
                )

                base_key = jax.random.PRNGKey(
                    sops_seed('scheduling', 'puzzle_4x6', variant=0, panel=PANELS['new_targets'],
                              method=11, model=replica, task=t_id, reset=reset)
                )

                def base_fn(o, g, key=base_key):
                    if ors_sample is None:
                        raise RuntimeError('Zero-fallback controller requested an ORS action')
                    act = np.asarray(ors_sample(np.asarray(o, np.float32), np.asarray(g, np.float32), temperature=0.0, seed=key))
                    return np.clip(act, -1.0, 1.0)

                flip_mask = generate_flip_mask(noise_type, burst_L, t_id, reset, n_steps=1001, n=N_BUTTONS)
                debouncer = CausalBitDebouncer(window=window, n=N_BUTTONS)

                clean_bits_prev = bits(obs, N_BUTTONS)
                perc_bits_prev = None
                false_triggers = 0
                clean_events = 0
                official = False
                first_success = None

                for step in range(1000):
                    cur_clean = bits(obs, N_BUTTONS)
                    noisy_obs = apply_flip_mask(obs, flip_mask[step], N_BUTTONS)
                    filt_obs, perc_bits = debouncer.filter_obs(noisy_obs)
                    if perc_bits_prev is not None and np.any((perc_bits != perc_bits_prev) & (perc_bits != cur_clean)):
                        false_triggers += 1
                    perc_bits_prev = perc_bits
                    clean_bits_prev = cur_clean

                    action = ctrl.step(filt_obs, goal, base_fn, done=False)

                    obs, _, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
                    obs = np.asarray(obs, dtype=np.float32)
                    cur_clean = bits(obs, N_BUTTONS)
                    if np.any(cur_clean ^ clean_bits_prev):
                        clean_events += 1
                    official = bool(info.get('success', False))
                    if official and first_success is None:
                        first_success = step + 1
                    if terminated or truncated:
                        end_noisy = apply_flip_mask(obs, flip_mask[step + 1], N_BUTTONS)
                        end_filt, _ = debouncer.filter_obs(end_noisy)
                        ctrl.step(end_filt, goal, base_fn, done=True)
                        break

                steps = first_success if first_success is not None else 1000
                rows.append({
                    'condition': condition_name,
                    'noise': noise_type,
                    'burst_L': burst_L,
                    'method': method_name,
                    'fallback': 'zero' if zero_timeout_fallback else 'ors',
                    'window': window,
                    'replica': replica,
                    'task': t_id,
                    'rank': int(task['rank']),
                    'reset': reset,
                    'official_success': int(official),
                    'actions': steps if official else 1000,
                    'C_H': steps if official else 1000,
                    'clean_events': clean_events,
                    'option_invocations': len(ctrl.invocations),
                    'false_triggers': false_triggers,
                    'flip_count_steps': int(flip_mask[: (first_success or 1000)].any(axis=1).sum()),
                    'error': '',
                })
    finally:
        env.close()

    assert len(rows) == 2400
    atomic_write_csv_gz(shard_path, rows, list(rows[0].keys()))
    return str(shard_path)


def _paired_diff(a: np.ndarray, b: np.ndarray, seed: int = 20261142) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if np.all(diff == 0.0):
        t_p, w_p = 1.0, 1.0
    else:
        t_p = float(stats.ttest_rel(a, b).pvalue)
        try:
            w_p = float(stats.wilcoxon(diff, zero_method='wilcox', method='auto').pvalue)
        except ValueError:
            w_p = 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(20000, len(diff)))
    boot = np.mean(diff[idx], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {'diff_mean': mean_d, 'diff_sd': sd_d, 'ci95_low': float(lo), 'ci95_high': float(hi), 'p_ttest': t_p, 'p_wilcoxon': w_p}


def summarize_results(*, zero_timeout_fallback: bool = False) -> dict[str, Any]:
    cond_summaries = []
    pm_s: dict[str, np.ndarray] = {}
    pm_ch: dict[str, np.ndarray] = {}
    total_eps = 0
    suffix = '__zero_fallback' if zero_timeout_fallback else ''

    for cond in CONDITIONS:
        cname = cond['name']
        m_s, m_ch, m_inv, m_ft = [], [], [], []
        c_eps = 0
        for r in range(8):
            sp = OUT_DIR / 'shards' / f'{cname}{suffix}_r{r}.csv.gz'
            rows = _cached_rows(sp, cond, r, zero_timeout_fallback)
            if rows is None:
                raise RuntimeError(f'Missing, incomplete, or mismatched debounce shard: {sp}')
            m_s.append(100.0 * float(np.mean([int(x['official_success']) for x in rows])))
            m_ch.append(float(np.mean([float(x['C_H']) for x in rows])))
            m_inv.append(float(np.mean([int(x['option_invocations']) for x in rows])))
            m_ft.append(float(np.mean([int(x['false_triggers']) for x in rows])))
            c_eps += len(rows)
        total_eps += c_eps
        arr_s = np.asarray(m_s, dtype=np.float64)
        arr_ch = np.asarray(m_ch, dtype=np.float64)
        pm_s[cname] = arr_s
        pm_ch[cname] = arr_ch
        cond_summaries.append({
            'condition': cname,
            'noise': cond['noise'],
            'burst_L': cond['burst_L'],
            'method': cond['method'],
            'window': cond['window'],
            'models': 8,
            'episodes': c_eps,
            'S_mean': float(arr_s.mean()),
            'S_sd': float(arr_s.std(ddof=1)),
            'C_H_mean': float(arr_ch.mean()),
            'C_H_sd': float(arr_ch.std(ddof=1)),
            'C_H_over_H_mean': float(arr_ch.mean() / 1000.0),
            'mean_option_invocations': float(np.mean(m_inv)),
            'mean_false_triggers': float(np.mean(m_ft)),
            'per_model_S': m_s,
            'per_model_C_H': m_ch,
        })

    assert total_eps == len(CONDITIONS) * 19200
    contrasts = {
        'iid_full_w3_minus_w1': {'S_pp': _paired_diff(pm_s['iid_p0.01__full__w3'], pm_s['iid_p0.01__full__w1']),
                                 'C_H': _paired_diff(pm_ch['iid_p0.01__full__w3'], pm_ch['iid_p0.01__full__w1'])},
        'iid_B4_w3_minus_w1': {'S_pp': _paired_diff(pm_s['iid_p0.01__B4__w3'], pm_s['iid_p0.01__B4__w1']),
                               'C_H': _paired_diff(pm_ch['iid_p0.01__B4__w3'], pm_ch['iid_p0.01__B4__w1'])},
        'burst_L2_full_w3_minus_w1': {'S_pp': _paired_diff(pm_s['burst_L2__full__w3'], pm_s['burst_L2__full__w1']),
                                      'C_H': _paired_diff(pm_ch['burst_L2__full__w3'], pm_ch['burst_L2__full__w1'])},
        'burst_L3_full_w3_minus_w1': {'S_pp': _paired_diff(pm_s['burst_L3__full__w3'], pm_s['burst_L3__full__w1']),
                                      'C_H': _paired_diff(pm_ch['burst_L3__full__w3'], pm_ch['burst_L3__full__w1'])},
        'burst_L5_full_w3_minus_w1': {'S_pp': _paired_diff(pm_s['burst_L5__full__w3'], pm_s['burst_L5__full__w1']),
                                      'C_H': _paired_diff(pm_ch['burst_L5__full__w3'], pm_ch['burst_L5__full__w1'])},
    }

    stem = 'summary_zero_fallback' if zero_timeout_fallback else 'summary'
    csv_path = OUT_DIR / f'{stem}.csv'
    csv_rows = [{k: c[k] for k in ('condition', 'noise', 'burst_L', 'method', 'window', 'episodes', 'S_mean', 'S_sd', 'C_H_mean', 'C_H_sd', 'C_H_over_H_mean', 'mean_option_invocations', 'mean_false_triggers')}
                for c in cond_summaries]
    csv_tmp = OUT_DIR / f'{stem}.csv.{os.getpid()}.tmp'
    with csv_tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    os.replace(csv_tmp, csv_path)

    res = {
        'complete': True,
        'errors': 0,
        'zero_timeout_fallback': zero_timeout_fallback,
        'total_episodes': total_eps,
        'parity_checks_vs_paper_tab_noise': None if zero_timeout_fallback else {
            'paper_iid_full_w1_S': 30.864583333333334,
            'actual_iid_full_w1_S': float(pm_s['iid_p0.01__full__w1'].mean()),
            'paper_iid_B4_w1_S': 62.921875,
            'actual_iid_B4_w1_S': float(pm_s['iid_p0.01__B4__w1'].mean()),
        },
        'conditions': cond_summaries,
        'paired_contrasts': contrasts,
    }
    atomic_write_json(OUT_DIR / f'{stem}.json', res)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', nargs='?', default='run', choices=('worker', 'run', 'summarize'))
    p.add_argument('--condition', choices=[c['name'] for c in CONDITIONS])
    p.add_argument('--replica', type=int, choices=range(8))
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--force', action='store_true')
    p.add_argument(
        '--zero-timeout-fallback',
        action='store_true',
        help='Evaluate with the local actor and zero-action timeout fallback (no ORS checkpoint needed).',
    )
    args = p.parse_args()

    if args.command == 'worker':
        assert args.condition and args.replica is not None
        print(
            run_eval_shard(
                args.condition,
                args.replica,
                force=args.force,
                zero_timeout_fallback=args.zero_timeout_fallback,
            ),
            flush=True,
        )
    elif args.command == 'summarize':
        res = summarize_results(zero_timeout_fallback=args.zero_timeout_fallback)
        print(json.dumps({'complete': res['complete'], 'total_episodes': res['total_episodes'],
                          'parity': res['parity_checks_vs_paper_tab_noise']}, indent=2))
    else:
        t0 = time.monotonic()
        jobs = [(c['name'], r) for c in CONDITIONS for r in range(8)]
        workers = max(1, min(args.workers, len(jobs), 24))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    run_eval_shard,
                    c,
                    r,
                    args.force,
                    zero_timeout_fallback=args.zero_timeout_fallback,
                )
                for c, r in jobs
            ]
            done = 0
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 8 == 0 or done == len(futs):
                    print(f'[observation_debounce] {done}/{len(futs)} shards completed ({time.monotonic() - t0:.1f}s)', flush=True)
        res = summarize_results(zero_timeout_fallback=args.zero_timeout_fallback)
        print(f'[observation_debounce COMPLETE] {res["total_episodes"]} eps in {time.monotonic() - t0:.1f}s; '
              f'parity={res["parity_checks_vs_paper_tab_noise"]}', flush=True)


if __name__ == '__main__':
    main()
