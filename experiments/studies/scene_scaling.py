#!/usr/bin/env python3
"""Appendix D.3 (Scene scaling): Scene matched-budget (100k-300k updates) CTA comparison and
Ours local actor capacity/training scaling (3x512, 100k-300k updates, planner unchanged).

Subcommands:
  train-actor   --replicas 0..7 --total-updates 300000
  eval-actor    --checkpoints 100000 200000 300000 --workers 18
  probe-actor   --checkpoints 100000 300000 --workers 18
  latency-actor --checkpoints 300000
  train-cta     --replicas 0..7 --total-updates 300000 --gpu-workers 2
  eval-cta      --checkpoints 100000 200000 300000 --workers 18
  summarize
"""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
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
from pathlib import Path
import pickle
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import _compat as fcntl

OUT_DIR = ROOT / 'results/studies/scene_scaling'
BASE_FORMAL = ROOT / 'results/scene'
BASE_EXAMPLES = ROOT / 'examples/scene'
BASE_RESETS = BASE_EXAMPLES / 'resets'
BASE_CTA = ROOT / 'results/chunked_baselines_v1'

MILESTONES = (100000, 200000, 300000)
SCALED_HIDDEN_DIMS = (512, 512, 512)
PROBE_STEPS = (MILESTONES[0], MILESTONES[-1])
PROBE_TYPES = ('button0', 'button1', 'drawer', 'window', 'cube_table', 'cube_drawer')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def atomic_write_json(dest: Path, obj: Any) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'{dest.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, dest)


def atomic_save_pickle_gz(dest: Path, obj: Any, compresslevel: int = 1) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'{dest.name}.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wb', compresslevel=compresslevel) as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, dest)


def atomic_write_csv_gz(dest: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'{dest.name}.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, dest)


def count_params(tree: Any) -> int:
    import jax
    return int(sum(int(np.asarray(x).size) for x in jax.tree_util.tree_leaves(tree)))


# ---------------------------------------------------------------------------
# Track 1: Scaled Local Actor (3 x 512, identical data, seeds, loss, optimizer)
# ---------------------------------------------------------------------------

def create_scaled_actor(init_seed: int, hidden_dims: tuple[int, ...] = SCALED_HIDDEN_DIMS):
    import jax
    import jax.numpy as jnp
    from flax.training.train_state import TrainState
    import optax
    from experiments.scene_config import CFG
    from experiments.scene_data import NAMES
    from experiments.scene_train import PhaseActor

    dim_file = BASE_FORMAL / 'data/summary.json'
    if not dim_file.exists():
        dim_file = BASE_EXAMPLES / 'data/summary.json'
    dims = json.loads(dim_file.read_text())
    nin = int(dims['observation_dim']) + len(NAMES) + 2 * int(dims['semantic_dim']) + len(CFG['execution']['phase_names'])
    action_dim = int(dims['action_dim'])
    lr = float(CFG['training']['actor']['lr'])
    module = PhaseActor(tuple(hidden_dims), action_dim)
    params = module.init(jax.random.PRNGKey(int(init_seed)), jnp.zeros((1, nin), dtype=jnp.float32))['params']
    state = TrainState.create(apply_fn=module.apply, params=params, tx=optax.adam(lr))
    return state, module, nin, action_dim


def actor_val_mse(model, module, val_seed: int) -> dict[str, float]:
    import jax.numpy as jnp
    from experiments.scene_config import CFG, fold_is_validation, path as formal_path
    from experiments.scene_train import actor_features

    rng = np.random.default_rng(val_seed)
    size = int(CFG['preflight']['batch_size'])
    with np.load(formal_path('public_data')) as z:
        obs, actions, sem, mean, std = z['observations'], z['actions'], z['semantics'], z['mean'], z['std']
    with np.load(formal_path('phase_segments')) as z:
        rows = z['segments']
    rows = rows[fold_is_validation(rows[:, 5])]
    metrics: dict[str, float] = {}
    all_sq = []
    for subtype, phase in sorted(set(zip(rows[:, 6], rows[:, 3]))):
        group = rows[(rows[:, 6] == subtype) & (rows[:, 3] == phase)]
        selected = group[rng.integers(len(group), size=size)]
        ix = selected[:, 0] + (rng.random(size) * (selected[:, 1] - selected[:, 0])).astype(int)
        x = actor_features(obs[ix], sem[ix], selected[:, 2], sem[selected[:, 4]], selected[:, 3], mean, std)
        pred = np.asarray(module.apply({'params': model.params}, jnp.asarray(x)))
        sq = (pred - actions[ix]) ** 2
        metrics[f'mse_subtype_{subtype}_phase_{phase}'] = float(np.mean(sq))
        all_sq.append(sq)
    metrics['mse_mean'] = float(np.mean(np.concatenate(all_sq, axis=0)))
    assert all(np.isfinite(v) for v in metrics.values())
    return metrics


def train_scaled_actor(replica: int, total_updates: int = 300000, milestones: tuple[int, ...] = MILESTONES) -> dict[str, Any]:
    import flax
    import jax
    import jax.numpy as jnp
    from experiments.scene_config import CFG, fold_is_validation, path as formal_path
    from experiments.scene_data import seed as scene_seed
    from experiments.scene_train import actor_features

    jax.config.update('jax_default_matmul_precision', 'highest')
    assert total_updates % 100 == 0
    dest = OUT_DIR / 'actors_3x512' / f'replica_{replica}'
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    summary_file = dest / 'summary.json'
    if summary_file.exists():
        old = json.loads(summary_file.read_text())
        if old.get('complete') and int(old.get('total_updates', 0)) == total_updates:
            all_ok = all((dest / f'ckpt_{m}.pkl.gz').exists() for m in milestones if m <= total_updates)
            if all_ok:
                return old

    init_seed = scene_seed('actor', replica, 'initialization', False)
    sampling_seed = scene_seed('actor', replica, 'sampling', False)
    val_seed = scene_seed('actor', replica, 'validation', False)
    batch_size = int(CFG['training']['actor']['batch_size'])
    block_updates = int(CFG['training']['actor']['block_updates'])
    log_interval = int(CFG['training']['actor']['log_interval'])

    model, module, nin, _ = create_scaled_actor(init_seed, SCALED_HIDDEN_DIMS)
    n_params = count_params(model.params)

    with np.load(formal_path('public_data')) as z:
        obs, act, sem, mean, std = z['observations'], z['actions'], z['semantics'], z['mean'], z['std']
    with np.load(formal_path('phase_segments')) as z:
        segments = z['segments']
    trainrows = segments[~fold_is_validation(segments[:, 5])]
    phase_keys = sorted(set(zip(trainrows[:, 6], trainrows[:, 3])))
    groups = [trainrows[(trainrows[:, 6] == st) & (trainrows[:, 3] == phase)] for st, phase in phase_keys]
    bank = np.zeros((len(groups), max(map(len, groups)), segments.shape[1]), np.int32)
    for gi, rows in enumerate(groups):
        bank[gi, :len(rows)] = rows
    obs_j, act_j, sem_j, mean_j, std_j, banks_j, lengths_j = map(
        jnp.asarray, (obs, act, sem, mean, std, bank, list(map(len, groups)))
    )
    sampler_key = jax.random.PRNGKey(sampling_seed)

    def one_update(carry, _):
        state, key = carry
        key, a, b, c = jax.random.split(key, 4)
        bucket = jax.random.randint(a, (batch_size,), 0, len(groups))
        ix_in_g = (jax.random.uniform(b, (batch_size,)) * lengths_j[bucket]).astype(jnp.int32)
        rows = banks_j[bucket, ix_in_g]
        ix = rows[:, 0] + (jax.random.uniform(c, (batch_size,)) * (rows[:, 1] - rows[:, 0])).astype(jnp.int32)
        features = actor_features(obs_j[ix], sem_j[ix], rows[:, 2], sem_j[rows[:, 4]], rows[:, 3], mean_j, std_j, jnp)

        def loss_fn(params):
            return 0.5 * jnp.square(module.apply({'params': params}, features) - act_j[ix]).sum(-1).mean()

        loss, grad = jax.value_and_grad(loss_fn)(state.params)
        return (state.apply_gradients(grads=grad), key), loss

    @jax.jit
    def actor_block(state, key):
        (state, key), loss = jax.lax.scan(one_update, (state, key), None, length=block_updates)
        return state, key, dict(actor_loss=loss.mean())

    step = 0
    prior_secs = 0.0
    milestone_metrics: dict[str, Any] = {}
    rolling = dest / 'rolling.pkl.gz'
    if rolling.exists():
        with gzip.open(rolling, 'rb') as f:
            saved = pickle.load(f)
        if int(saved['updates']) <= total_updates and tuple(saved['hidden_dims']) == SCALED_HIDDEN_DIMS:
            model = flax.serialization.from_state_dict(model, saved['state'])
            sampler_key = jnp.asarray(saved['sampler_key'])
            step = int(saved['updates'])
            prior_secs = float(saved['wall_seconds'])
            milestone_metrics = dict(saved.get('milestone_metrics', {}))

    began = time.monotonic()
    first_step = step
    with (dest / 'train.jsonl').open('a') as log_f:
        while step < total_updates:
            model, sampler_key, info = actor_block(model, sampler_key)
            step += block_updates
            if step % log_interval == 0 or step == total_updates or step in milestones:
                vals = {k: float(v) for k, v in jax.device_get(info).items()}
                assert all(np.isfinite(x) for x in vals.values()), vals
                row = dict(updates=step, wall_seconds=prior_secs + time.monotonic() - began, **vals)
                if step % 10000 == 0 or step in milestones or step == total_updates:
                    val_m = actor_val_mse(model, module, val_seed)
                    row['val_mse_mean'] = val_m['mse_mean']
                    row['val_mse_cube_table'] = val_m.get('mse_subtype_4_phase_0', float('nan'))
                    row['val_mse_cube_drawer'] = val_m.get('mse_subtype_5_phase_0', float('nan'))
                log_f.write(json.dumps(row) + '\n')
                log_f.flush()
                if step % 50000 == 0 or step == total_updates:
                    print(f'[Actor 3x512 r{replica}] step={step}/{total_updates} loss={vals["actor_loss"]:.5f} '
                          f'val_mse={row.get("val_mse_mean", -1):.5f} ({row["wall_seconds"]:.1f}s)', flush=True)
            if step in milestones or step == total_updates:
                ckpt_file = dest / f'ckpt_{step}.pkl.gz'
                params_sd = flax.serialization.to_state_dict(jax.device_get(model.params))
                val_m = actor_val_mse(model, module, val_seed)
                atomic_save_pickle_gz(ckpt_file, dict(
                    kind='actor_scaled',
                    replica=replica,
                    hidden_dims=list(SCALED_HIDDEN_DIMS),
                    param_count=n_params,
                    updates=step,
                    initialization_seed=init_seed,
                    sampling_seed=sampling_seed,
                    validation_seed=val_seed,
                    params=params_sd,
                    val_metrics=val_m,
                    wall_seconds=prior_secs + time.monotonic() - began,
                ))
                milestone_metrics[str(step)] = {
                    'checkpoint': str(ckpt_file),
                    'checkpoint_sha256': sha256_file(ckpt_file),
                    'val_mse_mean': val_m['mse_mean'],
                    'val_metrics': val_m,
                }
            if step % 50000 == 0 and step < total_updates:
                atomic_save_pickle_gz(rolling, dict(
                    hidden_dims=list(SCALED_HIDDEN_DIMS),
                    updates=step,
                    state=flax.serialization.to_state_dict(jax.device_get(model)),
                    sampler_key=np.asarray(jax.device_get(sampler_key)),
                    wall_seconds=prior_secs + time.monotonic() - began,
                    milestone_metrics=milestone_metrics,
                ))

    rolling.unlink(missing_ok=True)
    result = {
        'complete': True,
        'replica': replica,
        'hidden_dims': list(SCALED_HIDDEN_DIMS),
        'param_count': n_params,
        'total_updates': total_updates,
        'backend': jax.default_backend(),
        'wall_seconds': prior_secs + time.monotonic() - began,
        'milestones': milestone_metrics,
    }
    atomic_write_json(summary_file, result)
    return result


def load_scaled_actor_cpu(replica: int, ckpt_step: int):
    import flax
    import jax
    import jax.numpy as jnp

    ckpt_file = OUT_DIR / 'actors_3x512' / f'replica_{replica}' / f'ckpt_{ckpt_step}.pkl.gz'
    with gzip.open(ckpt_file, 'rb') as f:
        saved = pickle.load(f)
    state, module, _, _ = create_scaled_actor(saved['initialization_seed'], tuple(saved['hidden_dims']))
    params = flax.serialization.from_state_dict(state.params, saved['params'])

    @jax.jit
    def predict(features):
        return jnp.clip(module.apply({'params': params}, features), -1.0, 1.0)

    return predict, saved, sha256_file(ckpt_file)


def verify_actor_cuda_cpu_parity(replica: int = 0, ckpt_step: int = 300000) -> dict[str, Any]:
    """Run CUDA on GPU vs isolated CPU subprocess on 64 fixed validation inputs."""
    import jax
    import jax.numpy as jnp
    from experiments.scene_config import fold_is_validation, path as formal_path
    from experiments.scene_train import actor_features

    jax.config.update('jax_default_matmul_precision', 'highest')
    if os.environ.get('JAX_PLATFORMS') != 'cpu':
        assert jax.default_backend() == 'gpu', f'Expected gpu backend, got {jax.default_backend()}'
    with np.load(formal_path('public_data')) as z:
        obs, sem, mean, std = z['observations'], z['semantics'], z['mean'], z['std']
    with np.load(formal_path('phase_segments')) as z:
        rows = z['segments']
    rows = rows[fold_is_validation(rows[:, 5])][:64]
    x = actor_features(obs[rows[:, 0]], sem[rows[:, 0]], rows[:, 2], sem[rows[:, 4]], rows[:, 3], mean, std).astype(np.float32)

    pid = os.getpid()
    tmp_in = OUT_DIR / 'actors_3x512' / f'_parity_{pid}_inputs.npy'
    tmp_cpu = OUT_DIR / 'actors_3x512' / f'_parity_{pid}_cpu.npy'
    np.save(tmp_in, x)

    pred, _, ckpt_sha = load_scaled_actor_cpu(replica, ckpt_step)
    gpu_out = np.asarray(jax.vmap(pred)(jnp.asarray(x)))

    code = "\n".join([
        "import os",
        "os.environ['JAX_PLATFORMS'] = 'cpu'",
        "os.environ['CUDA_VISIBLE_DEVICES'] = ''",
        "os.environ['OMP_NUM_THREADS'] = '1'",
        "import numpy as np, jax, jax.numpy as jnp",
        "jax.config.update('jax_default_matmul_precision', 'highest')",
        "assert jax.default_backend() == 'cpu'",
        "import sys",
        f'sys.path.insert(0, {str(ROOT)!r})',
        "from experiments.studies.scene_scaling import load_scaled_actor_cpu",
        f"pred, _, _ = load_scaled_actor_cpu({replica}, {ckpt_step})",
        f'x = jnp.asarray(np.load({str(tmp_in)!r}))',
        "out = np.asarray(jax.vmap(pred)(x))",
        f'np.save({str(tmp_cpu)!r}, out)',
    ])
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    try:
        subprocess.run([sys.executable, '-c', code], env=env, check=True)
        cpu_out = np.load(tmp_cpu)
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_cpu.unlink(missing_ok=True)
    max_diff = float(np.max(np.abs(gpu_out - cpu_out)))
    res = {
        'replica': replica,
        'ckpt_step': ckpt_step,
        'checkpoint_sha256': ckpt_sha,
        'samples': int(len(x)),
        'max_abs_diff': max_diff,
        'passed': bool(np.isfinite(gpu_out).all() and np.isfinite(cpu_out).all() and max_diff < 1e-4),
    }
    atomic_write_json(OUT_DIR / 'actors_3x512' / 'parity_check.json', res)
    assert res['passed'], res
    return res


def _validated_eval_rows(path: Path, method: str, step: int, replica: int) -> list[dict] | None:
    if not path.is_file():
        return None
    with gzip.open(path, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(str(task), str(reset)) for task in range(1, 6) for reset in range(20)}
    if len(rows) != len(expected) or {(r['task'], r['reset']) for r in rows} != expected:
        return None
    if any(r['method'] != method or r['updates'] != str(step) or r['replica'] != str(replica)
           or r['error'] or r['official_success'] not in ('0', '1')
           or not 0 <= float(r['C_H']) <= 750 for r in rows):
        return None
    return rows


def eval_actor_shard(ckpt_step: int, replica: int, force: bool = False) -> str:
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')
    from experiments.scene_config import CFG, path as formal_path
    from experiments.scene_data import goal_hit
    from experiments.scene_evaluate import LocalExecution, make_env, native_goal_for_scoring
    from experiments.scene_events import semantics
    from experiments.scene_planner import full_plan

    shard_path = OUT_DIR / 'eval_actor' / f'ckpt_{ckpt_step}_r{replica}.csv.gz'
    if not force and _validated_eval_rows(shard_path, f'ours_3x512_{ckpt_step // 1000}k', ckpt_step, replica):
        return str(shard_path)

    with np.load(formal_path('public_data')) as z:
        mean, std = z['mean'], z['std']
    sup_file = BASE_FORMAL / 'data/support.json'
    if not sup_file.exists():
        sup_file = BASE_EXAMPLES / 'data/support.json'
    support = json.loads(sup_file.read_text())
    actor, saved, ckpt_sha = load_scaled_actor_cpu(replica, ckpt_step)

    env = make_env()
    horizon = int(CFG['environment']['horizon'])
    start_seed = int(CFG['seeds']['evaluation_start'])
    n_resets = int(CFG['evaluation']['resets_per_task'])
    rows: list[dict[str, Any]] = []
    try:
        for task in CFG['environment']['tasks']:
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
                if 'initial_observation_sha256' in ref and 'raw_goal_sha256' in ref:
                    assert hashlib.sha256(ob.tobytes()).hexdigest() == ref['initial_observation_sha256']
                    assert hashlib.sha256(raw_goal.tobytes()).hexdigest() == ref['raw_goal_sha256']
                else:
                    assert np.array_equal(ob, np.asarray(ref['initial_observation'], dtype=np.float32))
                    assert np.array_equal(raw_goal, np.asarray(ref['raw_goal'], dtype=np.float32))

                goal = semantics(raw_goal)
                active = None
                steps = 0
                success = False
                actor_calls = 0
                zero_actions = 0
                while steps < horizon:
                    if active is None:
                        req = full_plan(semantics(ob), goal, support, point=False)
                        if req is not None:
                            active = LocalExecution(actor, mean, std, support, handover=True)
                            active.start(ob, goal, req)
                    if active is None:
                        action = np.zeros(env.action_space.shape, dtype=np.float64)
                        zero_actions += 1
                    else:
                        action = active.action(ob)
                        actor_calls += 1
                    ob, _, terminated, truncated, info = env.step(action)
                    ob = np.asarray(ob, dtype=np.float32)
                    steps += 1
                    success = bool(info['success'])
                    if active is not None:
                        active.observe(ob)
                        if active.finished or success or terminated or truncated:
                            active = None
                    if success or terminated or truncated:
                        break
                native_goal = native_goal_for_scoring(env, task)
                consistent = bool(goal_hit(semantics(ob), native_goal, CFG['environment']['success_tolerance'] + CFG['environment']['scoring_slack']))
                assert (not success) or consistent
                rows.append({
                    'method': f'ours_3x512_{ckpt_step // 1000}k',
                    'updates': ckpt_step,
                    'replica': replica,
                    'checkpoint_sha256': ckpt_sha[:12],
                    'task': task,
                    'reset': offset,
                    'reset_seed': reset_seed,
                    'official_success': int(success),
                    'actions': steps,
                    'C_H': steps if success else horizon,
                    'actor_calls': actor_calls,
                    'zero_actions': zero_actions,
                    'error': '',
                })
    finally:
        env.close()

    assert len(rows) == 100
    atomic_write_csv_gz(shard_path, rows, list(rows[0].keys()))
    return str(shard_path)


def _validated_probe_rows(path: Path, step: int, replica: int) -> list[dict] | None:
    if not path.is_file():
        return None
    with gzip.open(path, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(kind, str(reset)) for kind in PROBE_TYPES for reset in range(10)}
    if len(rows) != len(expected) or {(r['probe_type'], r['reset']) for r in rows} != expected:
        return None
    if any(r['updates'] != str(step) or r['replica'] != str(replica) for r in rows):
        return None
    return rows


def probe_actor_shard(ckpt_step: int, replica: int, force: bool = False) -> str:
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')
    from experiments.scene_config import CFG, path as formal_path
    from experiments.scene_data import SEM, EXEC
    from experiments.scene_evaluate import LocalExecution, make_env, probe_target
    from experiments.scene_events import semantics

    shard_path = OUT_DIR / 'probe_actor' / f'ckpt_{ckpt_step}_r{replica}.csv.gz'
    if not force and _validated_probe_rows(shard_path, ckpt_step, replica):
        return str(shard_path)

    with np.load(formal_path('public_data')) as z:
        mean, std = z['mean'], z['std']
    sup_file = BASE_FORMAL / 'data/support.json'
    if not sup_file.exists():
        sup_file = BASE_EXAMPLES / 'data/support.json'
    support = json.loads(sup_file.read_text())
    actor, _, _ = load_scaled_actor_cpu(replica, ckpt_step)
    env = make_env()
    start_seed = int(CFG['seeds']['probe_start'])
    count = int(CFG['evaluation']['probe_resets_per_type'])
    rows: list[dict[str, Any]] = []
    try:
        for probe_type in CFG['probes']['types']:
            for offset in range(count):
                reset_seed = start_seed + offset
                np.random.seed(reset_seed)
                env.action_space.seed(reset_seed)
                ob, info = env.reset(seed=reset_seed, options={'task_id': CFG['probes']['context_task']})
                ob = np.asarray(ob, dtype=np.float32)
                goal = semantics(info['goal'])
                steps = 0
                attempted = False
                done = False
                effect = False
                handover = False
                while steps < CFG['environment']['horizon'] and not done:
                    s = semantics(ob)
                    if probe_type in ('drawer', 'cube_drawer') and s[3] < 0.5:
                        request = dict(skill=0, target=1.0)
                    elif probe_type == 'cube_drawer' and s[5] >= SEM['drawer_open_threshold']:
                        request = dict(skill=2, target=float(support['drawer_open']))
                    elif probe_type == 'window' and s[4] < 0.5:
                        request = dict(skill=1, target=1.0)
                    else:
                        request = probe_target(probe_type, s, support)
                        attempted = True
                    execution = LocalExecution(actor, mean, std, support, handover=True)
                    execution.start(ob, goal, request)
                    while not execution.finished and steps < CFG['environment']['horizon']:
                        action = execution.action(ob)
                        ob, _, terminated, truncated, _ = env.step(action)
                        ob = np.asarray(ob, dtype=np.float32)
                        steps += 1
                        execution.observe(ob)
                        if terminated or truncated:
                            done = True
                            break
                    if attempted:
                        effect = execution.reached_at is not None
                        handover = execution.clear_count >= EXEC['clear_frames']
                        break
                rows.append({
                    'updates': ckpt_step,
                    'replica': replica,
                    'probe_type': probe_type,
                    'reset': offset,
                    'reset_seed': reset_seed,
                    'attempted': int(attempted),
                    'effect_reached': int(effect),
                    'handover_clear': int(handover),
                    'actions': steps,
                })
    finally:
        env.close()
    assert len(rows) == 60
    atomic_write_csv_gz(shard_path, rows, list(rows[0].keys()))
    return str(shard_path)


def benchmark_actor_latency(ckpt_step: int = 300000) -> dict[str, Any]:
    """Single-core CPU per-action inference latency on the 100 native initial states x 8 models x 5 rounds."""
    code = "\n".join([
        "import os",
        "if hasattr(os, 'sched_setaffinity'): os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})",
        "os.environ['JAX_PLATFORMS'] = 'cpu'",
        "os.environ['CUDA_VISIBLE_DEVICES'] = ''",
        "for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'",
        "os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'",
        "import json, time, statistics, numpy as np, jax, jax.numpy as jnp",
        "jax.config.update('jax_default_matmul_precision', 'highest')",
        "assert jax.default_backend() == 'cpu' and (not hasattr(os, 'sched_getaffinity') or len(os.sched_getaffinity(0)) == 1)",
        "import sys",
        f'sys.path.insert(0, {str(ROOT)!r})',
        "from experiments.scene_config import path as formal_path",
        "from experiments.scene_train import actor_features",
        "from experiments.scene_events import semantics",
        "from experiments.scene_planner import full_plan",
        "from experiments.scene_data import request_target",
        "from experiments.studies.scene_scaling import load_scaled_actor_cpu, BASE_FORMAL, BASE_EXAMPLES, BASE_RESETS",
        "d = np.load(formal_path('public_data')); mean, std = d['mean'], d['std']",
        "sup_p = BASE_FORMAL / 'data/support.json'; sup = json.loads((sup_p if sup_p.exists() else BASE_EXAMPLES / 'data/support.json').read_text())",
        "inputs = []",
        "for t in range(1, 6):",
        "    for s_id in range(46000, 46020):",
        "        ep = json.loads((BASE_RESETS / f'task_{t}/episode_{s_id}.json').read_text())",
        "        ob = np.asarray(ep['initial_observation'], np.float32); g = semantics(np.asarray(ep['raw_goal'], np.float32))",
        "        sem_ob = semantics(ob); req = full_plan(sem_ob, g, sup, False); u = request_target(sem_ob, req)",
        "        inputs.append(jnp.asarray(actor_features(ob, sem_ob, int(req['skill']), u, 0, mean, std), np.float32))",
        "all_times = []",
        "for r in range(8):",
        f"    pred, _, _ = load_scaled_actor_cpu(r, {ckpt_step})",
        "    _ = np.asarray(pred(inputs[0])); _ = np.asarray(pred(inputs[1]))",
        "    for _ in range(5):",
        "        for x in inputs:",
        "            t0 = time.monotonic(); _ = np.asarray(pred(x)); all_times.append((time.monotonic() - t0) * 1000.0)",
        f"res = dict(ckpt_step={ckpt_step}, backend=jax.default_backend(), cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else [], calls=len(all_times), median_ms=statistics.median(all_times), p95_ms=float(np.quantile(all_times, 0.95)))",
        "print(json.dumps(res))",
    ])
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
    out = subprocess.check_output([sys.executable, '-c', code], env=env, text=True).strip()
    res = json.loads(out.splitlines()[-1])
    atomic_write_json(OUT_DIR / 'actors_3x512' / 'cpu_latency.json', res)
    return res


# ---------------------------------------------------------------------------
# Track 2: Official CTA 100k - 300k Curve (CUDA Training + CPU Eval)
# ---------------------------------------------------------------------------

def train_cta_replica(replica: int, total_updates: int = 300000, milestones: tuple[int, ...] = MILESTONES) -> dict[str, Any]:
    import flax
    import jax
    from experiments import chunked_baselines as base
    from experiments import cta_adapter as cta_mod

    jax.config.update('jax_default_matmul_precision', 'highest')

    dest = OUT_DIR / 'cta_curve' / f'replica_{replica}'
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    summary_file = dest / 'summary.json'
    if summary_file.exists():
        old = json.loads(summary_file.read_text())
        if old.get('complete') and int(old.get('total_updates', 0)) == total_updates:
            if all((dest / f'ckpt_{m}.pkl.gz').exists() for m in milestones if m <= total_updates):
                return old

    # Match the baseline data and seeds across all training budgets.
    cfg = cta_mod.configuration()
    arrays = base.raw_arrays('scene', 'CTA')
    init_seed = base.seed('scene', 'CTA', replica, 1)
    sampling_seed = base.seed('scene', 'CTA', replica, 2)
    sampler = cta_mod.make_sampler(arrays, cfg, sampling_seed)
    model = cta_mod.create(init_seed, sampler.sample(1), cfg)

    step = 0
    prior_secs = 0.0
    milestone_info: dict[str, Any] = {}
    rolling = dest / 'rolling.pkl.gz'
    if rolling.exists():
        saved = base.read_pickle(rolling)
        if int(saved['updates']) <= total_updates:
            model = flax.serialization.from_state_dict(model, saved['state'])
            model = jax.device_put(model)
            sampler.set_state(saved['sampler_rng'])
            step = int(saved['updates'])
            prior_secs = float(saved['wall_seconds'])
            milestone_info = dict(saved.get('milestone_info', {}))

    record = {
        'environment': 'scene',
        'method': 'CTA',
        'replica': replica,
        'config': base.jsonable(cfg),
        'initialization_seed': init_seed,
        'sampling_seed': sampling_seed,
        'total_updates': total_updates,
        'backend': jax.default_backend(),
    }
    atomic_write_json(dest / 'config.json', record)

    # Compute exact inference parameter count (matching audit.py definition if possible, plus total)
    total_params = count_params(model.network.params)

    prefetch = base.BatchPrefetch(sampler, total_updates, step, block=10)
    started = time.monotonic()
    consumed_state = sampler.get_state()
    log_interval = 1000
    try:
        with (dest / 'train.jsonl').open('a') as stream:
            while step < total_updates:
                batches, after_state = prefetch.next()
                for batch in batches:
                    model, metrics = model.update(batch)
                    step += 1
                consumed_state = after_state
                if step % log_interval == 0 or step == total_updates:
                    vals = {k: float(v) for k, v in jax.device_get(metrics).items()}
                    assert all(np.isfinite(x) for x in vals.values()), vals
                    row = dict(updates=step, wall_seconds=prior_secs + time.monotonic() - started, **vals)
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    if step % 25000 == 0 or step in milestones:
                        print(f'[CTA r{replica}] step={step}/{total_updates} '
                              f'low_mse={vals.get("low_actor/mse", -1):.5f} '
                              f'high_mse={vals.get("high_actor/mse", -1):.5f} '
                              f'({row["wall_seconds"]:.1f}s)', flush=True)
                if step in milestones or step == total_updates:
                    state_sd = flax.serialization.to_state_dict(jax.device_get(model))
                    state_sd['network']['opt_state'] = None
                    ckpt_path = dest / f'ckpt_{step}.pkl.gz'
                    base.save_pickle(ckpt_path, dict(
                        **record,
                        state=state_sd,
                        updates=step,
                        params_only=True,
                        wall_seconds=prior_secs + time.monotonic() - started,
                    ))
                    milestone_info[str(step)] = {
                        'checkpoint': str(ckpt_path),
                        'checkpoint_sha256': sha256_file(ckpt_path),
                        'updates': step,
                    }
                if step % 25000 == 0 and step < total_updates:
                    state_sd = flax.serialization.to_state_dict(jax.device_get(model))
                    base.save_pickle(rolling, dict(
                        **record,
                        state=state_sd,
                        updates=step,
                        params_only=False,
                        sampler_rng=consumed_state,
                        wall_seconds=prior_secs + time.monotonic() - started,
                        milestone_info=milestone_info,
                    ))
    finally:
        prefetch.close()

    rolling.unlink(missing_ok=True)
    result = {
        'complete': True,
        'replica': replica,
        'total_updates': total_updates,
        'total_param_count': total_params,
        'backend': jax.default_backend(),
        'wall_seconds': prior_secs + time.monotonic() - started,
        'milestones': milestone_info,
    }
    atomic_write_json(summary_file, result)
    return result


def load_cta_checkpoint(replica: int, ckpt_step: int):
    import flax
    import jax
    from experiments import chunked_baselines as base
    from experiments import cta_adapter as cta_mod

    ckpt_path = OUT_DIR / 'cta_curve' / f'replica_{replica}' / f'ckpt_{ckpt_step}.pkl.gz'
    saved = base.read_pickle(ckpt_path)
    assert int(saved['updates']) == ckpt_step and saved['params_only'] is True
    c = base.CFG['environments']['scene']
    example = dict(
        observations=np.zeros((1, c['observation_dim']), np.float32),
        actions=np.zeros((1, c['action_dim']), np.float32),
    )
    model = cta_mod.create(saved['initialization_seed'], example, saved['config'])
    template = model.replace(network=model.network.replace(opt_state=None))
    model = flax.serialization.from_state_dict(template, saved['state'])
    return jax.device_put(model), saved, sha256_file(ckpt_path)


def verify_cta_gpu_cpu_parity(replica: int = 0, ckpt_step: int = 100000) -> dict[str, Any]:
    import jax
    from experiments import chunked_baselines as base
    from experiments import cta_adapter as cta_mod

    jax.config.update('jax_default_matmul_precision', 'highest')
    if os.environ.get('JAX_PLATFORMS') != 'cpu':
        assert jax.default_backend() == 'gpu', f'Expected gpu backend, got {jax.default_backend()}'
    obs, goals = base.fixed_inputs('scene', 64)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(base.seed('scene', 'CTA', replica, 87)), len(goals)))

    model, _, ckpt_sha = load_cta_checkpoint(replica, ckpt_step)
    gpu_scalar = np.stack([np.asarray(cta_mod.action(model, o, g, k)) for o, g, k in zip(obs, goals, keys)])

    pid = os.getpid()
    tmp_obs = OUT_DIR / 'cta_curve' / f'_parity_{pid}_obs.npy'
    tmp_g = OUT_DIR / 'cta_curve' / f'_parity_{pid}_goals.npy'
    tmp_k = OUT_DIR / 'cta_curve' / f'_parity_{pid}_keys.npy'
    tmp_cpu = OUT_DIR / 'cta_curve' / f'_parity_{pid}_cpu.npy'
    np.save(tmp_obs, obs)
    np.save(tmp_g, goals)
    np.save(tmp_k, keys)

    code = "\n".join([
        "import os",
        "os.environ['JAX_PLATFORMS'] = 'cpu'",
        "os.environ['CUDA_VISIBLE_DEVICES'] = ''",
        "os.environ['OMP_NUM_THREADS'] = '1'",
        "import numpy as np, jax",
        "jax.config.update('jax_default_matmul_precision', 'highest')",
        "assert jax.default_backend() == 'cpu'",
        "import sys",
        f'sys.path.insert(0, {str(ROOT)!r})',
        "from experiments import cta_adapter as cta_mod",
        "from experiments.studies.scene_scaling import load_cta_checkpoint",
        f"m, _, _ = load_cta_checkpoint({replica}, {ckpt_step})",
        f'obs, g, k = np.load({str(tmp_obs)!r}), np.load({str(tmp_g)!r}), np.load({str(tmp_k)!r})',
        "outs = [np.asarray(cta_mod.action(m, obs[i:i+16], g[i:i+16], k[i:i+16])) for i in range(0, len(obs), 16)]",
        f'np.save({str(tmp_cpu)!r}, np.concatenate(outs, axis=0))',
    ])
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    try:
        subprocess.run([sys.executable, '-c', code], env=env, check=True)
        cpu_batch = np.load(tmp_cpu)
    finally:
        for f in (tmp_obs, tmp_g, tmp_k, tmp_cpu):
            f.unlink(missing_ok=True)
    max_diff = float(np.max(np.abs(gpu_scalar - cpu_batch)))
    res = {
        'replica': replica,
        'ckpt_step': ckpt_step,
        'checkpoint_sha256': ckpt_sha,
        'samples': int(len(obs)),
        'max_abs_diff': max_diff,
        'passed': bool(np.isfinite(gpu_scalar).all() and np.isfinite(cpu_batch).all() and max_diff <= 1e-5),
    }
    atomic_write_json(OUT_DIR / 'cta_curve' / 'parity_check.json', res)
    assert res['passed'], res
    return res


def eval_cta_shard(ckpt_step: int, replica: int, force: bool = False) -> str:
    """Evaluate 1 CTA checkpoint x 1 replica across all 5 Scene tasks x 20 resets (100 episodes)."""
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')
    from experiments import chunked_baselines as base
    from experiments import cta_adapter as cta_mod

    shard_path = OUT_DIR / 'eval_cta' / f'ckpt_{ckpt_step}_r{replica}.csv.gz'
    if not force and _validated_eval_rows(shard_path, f'cta_{ckpt_step // 1000}k', ckpt_step, replica):
        return str(shard_path)

    model, _, ckpt_sha = load_cta_checkpoint(replica, ckpt_step)
    common = base.reference()
    cfg = base.CFG['environments']['scene']
    horizon = int(cfg['horizon'])
    resets = int(base.CFG['evaluation']['resets_per_task'])
    batch_size = 16

    pending = deque()
    for task_id in range(1, 6):
        task_dict = dict(panel='official', task=task_id)
        for reset in range(resets):
            pending.append((task_dict, reset))

    envs = [common.make_environment('scene') for _ in range(batch_size)]
    slots: list[dict[str, Any] | None] = [None] * batch_size
    records: list[dict[str, Any]] = []

    def fill(i: int) -> None:
        if not pending:
            slots[i] = None
            return
        task, reset = pending.popleft()
        obs, goal, rs, ac = common.reset_episode(envs[i], 'scene', task, reset)
        ps = base.seed('scene', 'CTA', replica, 3, 1, task['task'], reset)
        keys = np.asarray(jax.vmap(lambda t: jax.random.fold_in(jax.random.PRNGKey(ps), t))(np.arange(horizon, dtype=np.uint32)))
        slots[i] = dict(task=task, reset=reset, obs=obs, goal=goal, reset_seed=rs, action_seed=ac,
                        policy_seed=ps, actions=0, keys=keys)

    try:
        for i in range(batch_size):
            fill(i)
        while any(s is not None for s in slots):
            example = next(s for s in slots if s is not None)
            obs_b = np.stack([(s or example)['obs'] for s in slots])
            goal_b = np.stack([(s or example)['goal'] for s in slots])
            key_b = np.stack([(s or example)['keys'][(s or example)['actions']] for s in slots])
            acts = np.asarray(cta_mod.action(model, obs_b, goal_b, key_b))
            for i, s in enumerate(slots):
                if s is None:
                    continue
                act = acts[i]
                assert act.shape == (cfg['action_dim'],) and np.isfinite(act).all()
                obs_next, _, term, trunc, info = envs[i].step(np.clip(act, -1.0, 1.0))
                s['obs'] = np.asarray(obs_next, dtype=np.float32)
                s['actions'] += 1
                success = bool(info['success'])
                if not (success or term or trunc or s['actions'] >= horizon):
                    continue
                public = common.check_endpoint('scene', envs[i], s['task'], s['obs'], s['goal'], success)
                records.append({
                    'method': f'cta_{ckpt_step // 1000}k',
                    'updates': ckpt_step,
                    'replica': replica,
                    'checkpoint_sha256': ckpt_sha[:12],
                    'task': s['task']['task'],
                    'reset': s['reset'],
                    'reset_seed': s['reset_seed'],
                    'official_success': int(success),
                    'public_success': int(public),
                    'actions': s['actions'],
                    'C_H': s['actions'] if success else horizon,
                    'error': '',
                })
                fill(i)
    finally:
        for env in envs:
            env.close()

    records.sort(key=lambda r: (int(r['task']), int(r['reset'])))
    assert len(records) == 100
    atomic_write_csv_gz(shard_path, records, list(records[0].keys()))
    return str(shard_path)


# ---------------------------------------------------------------------------
# Summary & Paired / Exploratory Bootstrap Analysis
# ---------------------------------------------------------------------------

def _bootstrap_contrast(arr_a: np.ndarray, arr_b: np.ndarray, paired_models: bool, seed: int = 20261132) -> dict[str, Any]:
    """arr_a, arr_b shape: (8, 5, 20, 2) where last dim is [official_success, C_H]."""
    n_boot = 20000
    rng = np.random.default_rng(seed)
    models, n_tasks, n_resets, _ = arr_a.shape
    task_ids = np.arange(n_tasks)
    draws_a = np.empty((n_boot, 2), dtype=np.float64)
    draws_b = np.empty((n_boot, 2), dtype=np.float64)
    for lo in range(0, n_boot, 200):
        hi = min(lo + 200, n_boot)
        b = hi - lo
        m_a = rng.integers(models, size=(b, models))
        m_b = m_a if paired_models else rng.integers(models, size=(b, models))
        r_ids = rng.integers(n_resets, size=(b, n_tasks, n_resets))
        draws_a[lo:hi] = arr_a[m_a[:, :, None, None], task_ids[None, None, :, None], r_ids[:, None, :, :]].mean((1, 2, 3))
        draws_b[lo:hi] = arr_b[m_b[:, :, None, None], task_ids[None, None, :, None], r_ids[:, None, :, :]].mean((1, 2, 3))

    out = {}
    for metric, mi, scale in [('S_pp', 0, 100.0), ('C_H', 1, 1.0)]:
        point = scale * float(arr_a[..., mi].mean() - arr_b[..., mi].mean())
        diff_draws = scale * (draws_a[:, mi] - draws_b[:, mi])
        ci_lo, ci_hi = np.quantile(diff_draws, [0.025, 0.975])
        p_boot = float((np.sum(np.abs(diff_draws - point) >= abs(point)) + 1) / (n_boot + 1))
        per_model_diff = scale * (arr_a[..., mi].mean((1, 2)) - arr_b[..., mi].mean((1, 2)))
        if paired_models:
            t_p = float(stats.ttest_rel(scale * arr_a[..., mi].mean((1, 2)), scale * arr_b[..., mi].mean((1, 2))).pvalue)
        else:
            t_p = float(stats.ttest_ind(scale * arr_a[..., mi].mean((1, 2)), scale * arr_b[..., mi].mean((1, 2)), equal_var=False).pvalue)
        out[metric] = {
            'diff_mean': point,
            'ci95_low': float(ci_lo),
            'ci95_high': float(ci_hi),
            'p_bootstrap': p_boot,
            'p_ttest': t_p,
        }
    return out


def _load_paper_reference_arrays():
    """Load the eight default Scene actors and CTA 1M from local evaluations."""
    ours = np.full((8, 5, 20, 2), np.nan)
    for r in range(8):
        for t in range(1, 6):
            for idx in range(20):
                seed_id = 46000 + idx
                ep = json.loads((BASE_FORMAL / f'evaluation/full/replica_{r}/task_{t}/episode_{seed_id}.json').read_text())
                if (ep['error'] or ep['method'] != 'full' or ep['replica'] != r or ep['task'] != t
                        or ep['reset'] != idx or ep['reset_seed'] != seed_id):
                    raise ValueError(f'Invalid Scene reference: replica {r}, task {t}, reset {idx}')
                ours[r, t - 1, idx] = [int(ep['official_success']), float(ep['C_H'])]
    assert np.isfinite(ours).all()

    cta_1m = np.full((8, 5, 20, 2), np.nan)
    for r in range(8):
        for shard in range(5):
            with gzip.open(BASE_CTA / f'evaluation/scene/CTA/replica_{r}/shard_{shard}/episodes.csv.gz', 'rt') as f:
                for row in csv.DictReader(f):
                    t = int(row['task'])
                    idx = int(row['reset'])
                    if (row['error'] or row['method'] != 'CTA' or int(row['replica']) != r
                            or not 1 <= t <= 5 or not 0 <= idx < 20 or np.isfinite(cta_1m[r, t - 1, idx, 0])):
                        raise ValueError(f'Invalid CTA reference: replica {r}, task {t}, reset {idx}')
                    cta_1m[r, t - 1, idx] = [int(row['official_success']), float(row['C_H'])]
    if not np.isfinite(cta_1m).all():
        raise ValueError('Incomplete CTA 1M reference episodes')
    return ours, cta_1m


def _array_summary(name: str, arr: np.ndarray, params: int, updates: int) -> dict[str, Any]:
    horizon = 750.0
    pm_s = 100.0 * arr[..., 0].mean((1, 2))
    pm_ch = arr[..., 1].mean((1, 2))
    per_task = {}
    for t in range(5):
        ts = 100.0 * arr[:, t, :, 0].mean(1)
        tch = arr[:, t, :, 1].mean(1)
        per_task[f'task_{t+1}'] = {
            'S_mean': float(ts.mean()),
            'S_sd': float(ts.std(ddof=1)),
            'C_H_mean': float(tch.mean()),
            'C_H_over_H_mean': float(tch.mean() / horizon),
        }
    return {
        'method': name,
        'updates': updates,
        'action_params': params,
        'models': 8,
        'episodes': int(arr[..., 0].size),
        'S_mean': float(pm_s.mean()),
        'S_sd': float(pm_s.std(ddof=1)),
        'C_H_mean': float(pm_ch.mean()),
        'C_H_sd': float(pm_ch.std(ddof=1)),
        'C_H_over_H_mean': float(pm_ch.mean() / horizon),
        'C_H_over_H_sd': float((pm_ch / horizon).std(ddof=1)),
        'per_model_S': pm_s.tolist(),
        'per_model_C_H': pm_ch.tolist(),
        'per_task': per_task,
    }


def summarize() -> dict[str, Any]:
    ours_2x256, cta_1m = _load_paper_reference_arrays()
    arrays: dict[str, np.ndarray] = {'ours_2x256_100k': ours_2x256, 'cta_1000k': cta_1m}
    meta: dict[str, tuple[int, int]] = {'ours_2x256_100k': (83973, 100000), 'cta_1000k': (2197701, 1000000)}

    missing = []
    for ckpt in MILESTONES:
        for folder, prefix, params in [('eval_actor', 'ours_3x512', 562693), ('eval_cta', 'cta', 2197701)]:
            key = f'{prefix}_{ckpt // 1000}k'
            arr = np.empty((8, 5, 20, 2))
            invalid = []
            for r in range(8):
                path = OUT_DIR / folder / f'ckpt_{ckpt}_r{r}.csv.gz'
                rows = _validated_eval_rows(path, key, ckpt, r)
                if rows is None:
                    invalid.append(str(path.relative_to(OUT_DIR)))
                    continue
                for row in rows:
                    arr[r, int(row['task']) - 1, int(row['reset'])] = [int(row['official_success']), float(row['C_H'])]
            if invalid:
                missing.extend(invalid)
            else:
                arrays[key] = arr
                meta[key] = (params, ckpt)

    methods_summary = [_array_summary(k, arrays[k], *meta[k]) for k in arrays]

    # Local skill probes for 3x512
    probes_summary = {}
    for ckpt in PROBE_STEPS:
        probes = []
        for r in range(8):
            path = OUT_DIR / 'probe_actor' / f'ckpt_{ckpt}_r{r}.csv.gz'
            rows = _validated_probe_rows(path, ckpt, r)
            if rows is None:
                missing.append(str(path.relative_to(OUT_DIR)))
            else:
                probes.append(rows)
        if len(probes) != 8:
            continue
        pt_summary = {}
        for pt in PROBE_TYPES:
            eff_m = []
            ho_m = []
            act_m = []
            for rows in probes:
                sub = [row for row in rows if row['probe_type'] == pt]
                eff_m.append(100.0 * float(np.mean([int(x['effect_reached']) for x in sub])))
                ho_m.append(100.0 * float(np.mean([int(x['handover_clear']) for x in sub])))
                act_m.append(float(np.mean([int(x['actions']) for x in sub])))
            pt_summary[pt] = {
                'effect_mean_pct': float(np.mean(eff_m)),
                'effect_sd_pct': float(np.std(eff_m, ddof=1)),
                'handover_mean_pct': float(np.mean(ho_m)),
                'handover_sd_pct': float(np.std(ho_m, ddof=1)),
                'actions_mean': float(np.mean(act_m)),
            }
        probes_summary[f'ours_3x512_{ckpt // 1000}k'] = pt_summary

    # Key statistical contrasts
    contrasts = {}
    if 'cta_100k' in arrays:
        contrasts['ours_2x256_100k_minus_cta_100k'] = _bootstrap_contrast(arrays['ours_2x256_100k'], arrays['cta_100k'], paired_models=False)
    for ckpt in MILESTONES:
        uk = f'ours_3x512_{ckpt // 1000}k'
        ck = f'cta_{ckpt // 1000}k'
        if uk in arrays:
            contrasts[f'{uk}_minus_ours_2x256_100k'] = _bootstrap_contrast(arrays[uk], arrays['ours_2x256_100k'], paired_models=True)
            contrasts[f'{uk}_minus_cta_1000k'] = _bootstrap_contrast(arrays[uk], arrays['cta_1000k'], paired_models=False)
        if uk in arrays and ck in arrays:
            contrasts[f'{uk}_minus_{ck}'] = _bootstrap_contrast(arrays[uk], arrays[ck], paired_models=False)

    lat_file = OUT_DIR / 'actors_3x512' / 'cpu_latency.json'
    latency = json.loads(lat_file.read_text()) if lat_file.exists() else None
    if (not latency or latency.get('ckpt_step') != MILESTONES[-1] or latency.get('backend') != 'cpu'
            or latency.get('calls') != 4000 or not 0 < latency['median_ms'] <= latency['p95_ms']):
        missing.append(str(lat_file.relative_to(OUT_DIR)))

    # Partial milestone diagnostics are useful during training, but must never
    # replace the full study's tables.
    res = {
        'complete': not missing,
        'errors': 0,
        'methods': methods_summary,
        'contrasts': contrasts,
        'probes_3x512': probes_summary,
        'latency_3x512': latency,
    }
    if missing:
        return dict(res, missing_or_invalid=missing)

    csv_rows = []
    for m in methods_summary:
        r = {
            'method': m['method'],
            'updates': m['updates'],
            'action_params': m['action_params'],
            'episodes': m['episodes'],
            'S_mean': f"{m['S_mean']:.4f}",
            'S_sd': f"{m['S_sd']:.4f}",
            'C_H_mean': f"{m['C_H_mean']:.4f}",
            'C_H_sd': f"{m['C_H_sd']:.4f}",
            'C_H_over_H_mean': f"{m['C_H_over_H_mean']:.4f}",
        }
        for t in range(1, 6):
            r[f'task_{t}_S'] = f"{m['per_task'][f'task_{t}']['S_mean']:.2f}"
        csv_rows.append(r)
    csv_tmp = OUT_DIR / f'summary.csv.{os.getpid()}.tmp'
    with csv_tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    os.replace(csv_tmp, OUT_DIR / 'summary.csv')

    atomic_write_json(OUT_DIR / 'summary.json', res)
    return res


def _run_cta_worker_subproc(replica: int, total_updates: int) -> None:
    cmd = [
        sys.executable, '-m', 'experiments.studies.scene_scaling', 'train-cta-one',
        '--replica', str(replica), '--total-updates', str(total_updates),
    ]
    env = os.environ.copy()
    env.update(XLA_PYTHON_CLIENT_PREALLOCATE='false',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    prev_py = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{ROOT}{os.pathsep}{prev_py}' if prev_py else str(ROOT)
    log = OUT_DIR / 'cta_curve' / f'replica_{replica}' / 'driver.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as f:
        res = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        raise RuntimeError(f'CTA training failed for replica {replica} (code {res.returncode}), check {log}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('train-actor', 'eval-actor', 'probe-actor', 'latency-actor',
                                       'train-cta', 'train-cta-one', 'eval-cta', 'summarize'))
    p.add_argument('--replicas', type=int, nargs='+', default=list(range(8)))
    p.add_argument('--replica', type=int, default=0)
    p.add_argument('--total-updates', type=int, default=300000)
    p.add_argument('--checkpoints', type=int, nargs='+', default=list(MILESTONES))
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--gpu-workers', type=int, default=2)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    if args.command == 'train-actor':
        import jax
        for r in args.replicas:
            train_scaled_actor(r, total_updates=args.total_updates)
        if 0 in args.replicas and args.total_updates >= 300000 and jax.default_backend() == 'gpu':
            verify_actor_cuda_cpu_parity(0, 300000)
    elif args.command == 'eval-actor':
        os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        jobs = [(c, r) for c in args.checkpoints for r in args.replicas]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs), 24)) as pool:
            futs = [pool.submit(eval_actor_shard, c, r, args.force) for c, r in jobs]
            for fut in as_completed(futs):
                fut.result()
        print(f'[scene_scaling eval-actor] Completed {len(jobs)} shards', flush=True)
    elif args.command == 'probe-actor':
        os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        ckpts = [c for c in args.checkpoints if c in PROBE_STEPS] or list(args.checkpoints)
        jobs = [(c, r) for c in ckpts for r in args.replicas]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs), 24)) as pool:
            futs = [pool.submit(probe_actor_shard, c, r, args.force) for c, r in jobs]
            for fut in as_completed(futs):
                fut.result()
        print(f'[scene_scaling probe-actor] Completed {len(jobs)} shards', flush=True)
    elif args.command == 'latency-actor':
        os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        res = benchmark_actor_latency(max(args.checkpoints))
        print(json.dumps(res, indent=2), flush=True)
    elif args.command == 'train-cta-one':
        train_cta_replica(args.replica, total_updates=args.total_updates)
    elif args.command == 'train-cta':
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.gpu_workers) as pool:
            futs = [pool.submit(_run_cta_worker_subproc, r, args.total_updates) for r in args.replicas]
            for fut in as_completed(futs):
                fut.result()
        import jax
        if 0 in args.replicas and args.total_updates >= 100000 and jax.default_backend() == 'gpu':
            verify_cta_gpu_cpu_parity(0, 100000)
        print(f'[scene_scaling train-cta] Completed {len(args.replicas)} replicas', flush=True)
    elif args.command == 'eval-cta':
        os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        jobs = [(c, r) for c in args.checkpoints for r in args.replicas]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs), 24)) as pool:
            futs = [pool.submit(eval_cta_shard, c, r, args.force) for c, r in jobs]
            for fut in as_completed(futs):
                fut.result()
        print(f'[scene_scaling eval-cta] Completed {len(jobs)} shards', flush=True)
    elif args.command == 'summarize':
        res = summarize()
        if not res['complete']:
            raise RuntimeError(f"Incomplete evaluation; summary not published: {res['missing_or_invalid']}")
        print(json.dumps({'methods': [{k: m[k] for k in ('method', 'S_mean', 'S_sd', 'C_H_mean')} for m in res['methods']],
                          'contrasts': res['contrasts']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
