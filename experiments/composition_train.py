"""Fixed-budget, resumable training for the composition matrix."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results/composition/pipeline/jax_cache'))
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import argparse
import csv
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[1])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
from functools import partial
import gzip
import json
from pathlib import Path
import pickle
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import flax
import jax
import numpy as np
from experiments.composition_data import OUT, ClipData, seed, write_json
from experiments.composition_models import CONFIGS, create

def location(kind, view, replica, development=False):
    return OUT / ('development' if development else 'training') / (kind + '_' + ('shared' if kind == 'actor' else view)) / f'replica_{replica}'

def atomic_pickle(path, value):
    temp = path.with_name(path.name + '.tmp')
    with gzip.open(temp, 'wb', compresslevel=1) as f:
        pickle.dump(value, f, protocol=5)
    os.replace(temp, path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=list(CONFIGS), required=True)
    p.add_argument('--view', choices=['H', 'R'], default='H')
    p.add_argument('--replica', type=int, required=True)
    p.add_argument('--development', action='store_true')
    p.add_argument('--updates', type=int)
    p.add_argument('--block-size', type=int, default=10)
    a = p.parse_args()
    if a.kind == 'actor' and a.view != 'H':
        raise ValueError('There is one shared actor, not two trained copies')
    if not 0 <= a.replica < 8:
        raise ValueError('Replica outside fixed matrix')
    if a.development:
        if not a.updates or a.updates > 10000:
            raise ValueError('Each implementation/throughput run is at most 10k updates')
        total = a.updates
        binding = 'development_before_freeze'
    else:
        if a.updates:
            raise ValueError('Formal training budget cannot be shortened')
        if a.kind == 'actor':
            raise ValueError('Train the shared actor with puzzle_train.py and reuse it for this comparison')
        total = CONFIGS[a.kind]['updates']
    target = location(a.kind, a.view, a.replica, a.development)
    target.mkdir(parents=True, exist_ok=True)
    lock = (target / 'training.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    summary = target / 'summary.json'
    checkpoint = target / 'checkpoint.pkl.gz'
    if summary.exists() and json.loads(summary.read_text()).get('complete'):
        prior = json.loads(summary.read_text())
        assert prior['updates'] == total
        return
    purpose = {'actor': 51, 'iql': 52, 'sharsa': 53}[a.kind] + (1000 if a.development else 0)
    model_seed = seed(purpose, a.replica)
    sampler_seed = seed(purpose + 100, a.replica)
    rng = np.random.default_rng(sampler_seed)
    data = ClipData(a.view, rng)
    model = create(a.kind, model_seed, data.prototypes)
    updates = 0
    prior_seconds = 0.0
    attempt = 1
    if checkpoint.exists():
        with gzip.open(checkpoint, 'rb') as f:
            saved = pickle.load(f)
        assert saved['total_updates'] == total
        state = saved['agent']
        if not saved.get('optimizer_retained', True):
            assert saved['updates'] == total
            state['network']['opt_state'] = flax.serialization.to_state_dict(model.network.opt_state)
        model = flax.serialization.from_state_dict(model, state)
        rng.bit_generator.state = saved['sampler_rng']
        updates = saved['updates']
        prior_seconds = saved['wall_seconds']
        attempt = saved['attempt'] + 1
        data.audit.update(saved['data_audit'])
    started = time.monotonic()
    train_started = started
    start_updates = updates
    config = dict(kind=a.kind, view=a.view, replica=a.replica, seed=model_seed, sampler_seed=sampler_seed, development=a.development, config=CONFIGS[a.kind], source=str(OUT / 'data/summary.json'), old_weights_loaded=False, guard_used_for_fitting=False, backend=jax.default_backend(), devices=[str(x) for x in jax.devices()], cpu_affinity=sorted(os.sched_getaffinity(0)), parameters=sum((x.size for x in jax.tree_util.tree_leaves(model.network.params))), software=dict(jax=jax.__version__, flax=flax.__version__, numpy=np.__version__), matrix_precision=str(jax.config.jax_default_matmul_precision))
    write_json(target / 'config.json', config)

    @jax.jit
    def block(model, batches):
        model, info = jax.lax.scan(lambda m, b: m.update(b), model, batches)
        return (model, jax.tree_util.tree_map(lambda x: x.mean(0), info))
    print('TRAIN_START', json.dumps(config), flush=True)
    with (target / 'train.csv').open('a', newline='') as f:
        writer = None
        while updates < total:
            count = min(a.block_size, total - updates)
            batches = [data.sample(a.kind, CONFIGS[a.kind]['batch_size']) for _ in range(count)]
            batches = {k: np.stack([b[k] for b in batches]) for k in batches[0]}
            model, info = block(model, batches)
            updates += count
            if updates % 1000 == 0 or updates == total:
                metrics = {k: float(v) for k, v in jax.device_get(info).items()}
                if not all((np.isfinite(v) for v in metrics.values())):
                    raise FloatingPointError('Nonfinite training metrics')
                elapsed = time.monotonic() - started
                row = dict(attempt=attempt, updates=updates, wall_seconds=prior_seconds + elapsed, updates_per_second=(updates - start_updates) / max(elapsed, 1e-06), **metrics)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                status = dict(config, complete=False, updates=updates, wall_seconds=prior_seconds + elapsed, updates_per_second=row['updates_per_second'], attempt=attempt, data_audit=dict(data.audit), updated_at=time.time())
                write_json(target / 'status.json', status)
                print('UPDATES', updates, 'UPDATES_PER_SECOND', round(row['updates_per_second'], 3), flush=True)
            if updates % 25000 == 0 or updates == total or (a.kind == 'actor' and updates % 5000 == 0):
                if shutil.disk_usage(OUT).free < 8 * (1 << 30):
                    raise OSError('8 GiB evidence-preservation free-space floor reached')
                host = flax.serialization.to_state_dict(jax.device_get(model))
                if updates == total:
                    host['network']['opt_state'] = None
                atomic_pickle(checkpoint, dict(config, agent=host, updates=updates, total_updates=total, sampler_rng=rng.bit_generator.state, wall_seconds=prior_seconds + time.monotonic() - started, optimizer_retained=updates < total, attempt=attempt, data_audit=dict(data.audit)))
    assert int(model.network.step) == total + 1
    result = dict(config, complete=True, updates=updates, checkpoint=str(checkpoint), checkpoint_bytes=checkpoint.stat().st_size, wall_seconds=prior_seconds + time.monotonic() - started, attempts=attempt, data_audit=dict(data.audit), optimizer_retained=False, network_step=int(model.network.step), completed_at=time.time())
    write_json(summary, result)
    write_json(target / 'status.json', result)
    print('TRAIN_COMPLETE', json.dumps(result), flush=True)
if __name__ == '__main__':
    main()
