"""Train the unmodified OGBench reference agents with resumable local logging."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
import argparse
import csv
import gzip
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[1])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
import importlib
import json
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.puzzle_evaluation_config import OUTPUT, ENVIRONMENTS, OFFICIAL_OVERRIDES, TRAIN_STEPS, CHECKPOINT_STEPS, seed
from experiments.datasets import load_raw, compact
from experiments.array_checks import same_parameter_tree
REFERENCE = ROOT / 'third_party/ogbench_reference'
sys.path.insert(0, str(REFERENCE))
sys.path.insert(0, str(REFERENCE / 'impls'))
import flax
import jax
import numpy as np
from ogbench.utils import load_dataset
from utils.datasets import Dataset, GCDataset, HGCDataset

def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with gzip.open(temp, 'wb', compresslevel=1) as f:
        pickle.dump(value, f, protocol=5)
    os.replace(temp, path)

def restore_evaluation(agent, path):
    with gzip.open(path, 'rb') as f:
        d = pickle.load(f)
    params = flax.serialization.from_state_dict(agent.network.params, d['params'])
    return agent.replace(network=agent.network.replace(params=params, step=d['network_step']), rng=d['rng'])

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--environment', required=True, choices=ENVIRONMENTS)
    p.add_argument('--method', required=True, choices=OFFICIAL_OVERRIDES)
    p.add_argument('--replica', type=int, required=True)
    p.add_argument('--variant', type=int, default=0)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--output-root', type=Path, default=OUTPUT)
    p.add_argument('--benchmark-updates', type=int, default=0)
    p.add_argument('--scan-steps', type=int, default=25)
    args = p.parse_args()
    assert 0 <= args.replica < 8
    env, _, n = ENVIRONMENTS[args.environment]
    method = args.method
    model_seed = seed('training', args.environment, variant=args.variant, method=list(OFFICIAL_OVERRIDES).index(method) + 5, model=args.replica, axis=99 if args.benchmark_updates else 0)
    directory = args.output_root / ('development_training' if args.benchmark_updates else 'models') / args.environment / f'variant_{args.variant}' / method / f'seed_{model_seed}'
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / 'training.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not args.benchmark_updates:
        from experiments.array_checks import checkpoint_ready
        if checkpoint_ready(directory / f'checkpoint_{TRAIN_STEPS}.pkl.gz', dict(environment=env, variant=args.variant, method=method, updates=TRAIN_STEPS, seed=model_seed)):
            print('TRAINING_TARGET_ALREADY_AVAILABLE', directory, TRAIN_STEPS, flush=True)
            return
    if (directory / 'training_summary.json').exists():
        existing = json.loads((directory / 'training_summary.json').read_text())
        if existing.get('complete'):
            if args.benchmark_updates:
                print('Already complete:', directory, flush=True)
                return
            raise RuntimeError('Completed training is missing its required one-million-update checkpoint')
    module = importlib.import_module('agents.' + method.lower())
    cls = getattr(module, method + 'Agent')
    config = dict(module.get_config())
    config.update(OFFICIAL_OVERRIDES[method])
    execution = dict(backend=jax.default_backend(), jax_version=jax.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)), devices=[str(device) for device in jax.devices()])
    (directory / 'config.json').write_text(json.dumps(dict(environment=env, variant=args.variant, method=method, replica=args.replica, seed=model_seed, agent=config, train_steps=TRAIN_STEPS, checkpoint_steps=CHECKPOINT_STEPS, reference_revision='1d4140997f60c52c6fb0702ec100dc988b18c548', development_only=bool(args.benchmark_updates), execution=execution), indent=2) + '\n')
    random.seed(model_seed)
    np.random.seed(model_seed)
    source = args.dataset or Path('datasets') / (env + '.npz')
    if args.variant:
        assert args.dataset is not None and source.is_dir(), 'Variant training requires its own collected dataset'
        collection = json.loads((source / 'collection_summary.json').read_text())
        assert collection['complete'] and collection['environment'] == args.environment and (collection['variant'] == args.variant)
    began = time.monotonic()
    raw = compact(load_raw(source)) if source.is_dir() else load_dataset(str(source), compact_dataset=True)
    dataset = {'GCDataset': GCDataset, 'HGCDataset': HGCDataset}[config['dataset_class']](Dataset.create(**raw), config)
    example = dataset.sample(1)
    agent = cls.create(model_seed, example['observations'], example['actions'], config)
    resume = directory / 'training_state.pkl.gz'
    completed = 0
    prior_seconds = 0.0
    attempt = 1
    if resume.exists():
        with gzip.open(resume, 'rb') as f:
            state = pickle.load(f)
        agent = flax.serialization.from_state_dict(agent, state['agent'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        completed = state['updates']
        prior_seconds = state['wall_seconds']
        attempt = state['attempt'] + 1
    target = args.benchmark_updates or TRAIN_STEPS

    @jax.jit
    def block_update(model, batches):

        def update(m, b):
            m, info = m.update(b)
            return (m, info)
        model, infos = jax.lax.scan(update, model, batches)
        return (model, jax.tree_util.tree_map(lambda x: x.mean(axis=0), infos))
    scan_check = None
    if args.benchmark_updates:
        probe_batches = [dataset.sample(config['batch_size']) for _ in range(2)]
        sequential = agent
        for batch in probe_batches:
            sequential, _ = sequential.update(batch)
        packed = {k: np.stack([b[k] for b in probe_batches]) for k in probe_batches[0]}
        scanned, _ = block_update(agent, packed)
        max_error = 0.0
        for a, b in zip(jax.tree_util.tree_leaves(sequential), jax.tree_util.tree_leaves(scanned)):
            a, b = (np.asarray(a), np.asarray(b))
            if np.issubdtype(a.dtype, np.inexact):
                max_error = max(max_error, float(np.max(np.abs(a - b))))
                np.testing.assert_allclose(a, b, rtol=1e-05, atol=1e-06)
            else:
                np.testing.assert_array_equal(a, b)
        scan_check = dict(passed=True, updates_per_path=2, additional_computed_updates=4, max_absolute_error=max_error)
        print('SCAN_EQUIVALENCE', json.dumps(scan_check), flush=True)

    def save_checkpoint(step):
        checkpoint = directory / f'checkpoint_{step}.pkl.gz'
        payload = dict(params=flax.serialization.to_state_dict(jax.device_get(agent.network.params)), network_step=int(agent.network.step), rng=np.asarray(agent.rng), updates=step, config=config, seed=model_seed, environment=env, variant=args.variant, method=method, replica=args.replica, execution=execution, dataset=str(source), reference_revision='1d4140997f60c52c6fb0702ec100dc988b18c548')
        if checkpoint.exists():
            with gzip.open(checkpoint, 'rb') as f:
                previous = pickle.load(f)
            if previous['updates'] != step or not same_parameter_tree(previous['params'], payload['params']):
                raise RuntimeError('A previously evaluated checkpoint changed on resume; affected evaluations require an explicit rerun')
        else:
            atomic_pickle(checkpoint, payload)
        restored = restore_evaluation(agent, checkpoint)
        probe_obs = example['observations']
        probe_goal = probe_obs
        kwargs = dict(observations=probe_obs, goals=probe_goal, seed=jax.random.PRNGKey(0), temperature=0.0)
        assert np.array_equal(np.asarray(agent.sample_actions(**kwargs)), np.asarray(restored.sample_actions(**kwargs)))
    if completed and (completed in CHECKPOINT_STEPS or completed == target):
        save_checkpoint(completed)
    log = directory / 'train.csv'
    log_file = log.open('a', newline='')
    writer = None
    last_log = time.monotonic()
    last_log_step = completed
    try:
        while completed < target:
            next_save = min([s for s in CHECKPOINT_STEPS if s > completed] + [target])
            amount = min(args.scan_steps, target - completed, next_save - completed)
            batches = [dataset.sample(config['batch_size']) for _ in range(amount)]
            stacked = {k: np.stack([b[k] for b in batches]) for k in batches[0]}
            agent, info = block_update(agent, stacked)
            completed += amount
            if completed % 1000 == 0 or completed == target:
                info = jax.device_get(info)
                assert all((np.all(np.isfinite(v)) for v in info.values())), 'Nonfinite training metric'
                now = time.monotonic()
                row = dict(attempt=attempt, updates=completed, wall_seconds=prior_seconds + now - began, interval_updates_per_second=(completed - last_log_step) / (now - last_log), **{k: float(v) for k, v in info.items()})
                if writer is None:
                    writer = csv.DictWriter(log_file, fieldnames=list(row))
                    if log_file.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                log_file.flush()
                print(json.dumps({k: row[k] for k in ['updates', 'wall_seconds', 'interval_updates_per_second']}), flush=True)
                last_log = now
                last_log_step = completed
            if completed % 100000 == 0 or completed == target:
                atomic_pickle(resume, dict(agent=flax.serialization.to_state_dict(jax.device_get(agent)), updates=completed, numpy_rng=np.random.get_state(), python_rng=random.getstate(), wall_seconds=prior_seconds + time.monotonic() - began, attempt=attempt))
            if completed in CHECKPOINT_STEPS or (args.benchmark_updates and completed == target):
                save_checkpoint(completed)
            if completed % 1000 == 0 and shutil.disk_usage(directory).free < 3 * 1024 ** 3:
                atomic_pickle(resume, dict(agent=flax.serialization.to_state_dict(jax.device_get(agent)), updates=completed, numpy_rng=np.random.get_state(), python_rng=random.getstate(), wall_seconds=prior_seconds + time.monotonic() - began, attempt=attempt))
                raise RuntimeError('Insufficient output space: training paused with full resume state; budget unchanged.')
        summary = dict(complete=True, development_only=bool(args.benchmark_updates), environment=env, variant=args.variant, method=method, execution=execution, replica=args.replica, seed=model_seed, updates=completed, batch_size=config['batch_size'], parameter_count=sum((x.size for x in jax.tree_util.tree_leaves(agent.network.params))), wall_seconds=prior_seconds + time.monotonic() - began, attempts=attempt, scan_steps=args.scan_steps, scan_equivalence_check=scan_check, completed_optimizer_cache_retained=False)
        expected_steps = [target] if args.benchmark_updates else CHECKPOINT_STEPS
        assert all(((directory / f'checkpoint_{step}.pkl.gz').is_file() for step in expected_steps))
        (directory / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        resume.unlink(missing_ok=True)
        print('TRAINING_COMPLETE', json.dumps(summary), flush=True)
    finally:
        log_file.close()
if __name__ == '__main__':
    main()
