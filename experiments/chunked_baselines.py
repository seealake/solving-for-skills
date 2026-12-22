"""Train and evaluate DQC and CTA with action chunks and paired resets."""
from __future__ import annotations
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[1])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
import gzip
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import tempfile
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = Path(__file__).with_name('chunked_baselines_config.json')
CFG = json.loads(CONFIG.read_text())
OUT = ROOT / CFG['output']
SCRIPT = Path(__file__).resolve()
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('MUJOCO_GL', 'egl')

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def save_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wb', compresslevel=1) as stream:
        pickle.dump(value, stream, protocol=5)
    tmp.replace(path)

def read_pickle(path):
    with gzip.open(path, 'rb') as stream:
        return pickle.load(stream)

def jsonable(value):
    return json.loads(json.dumps(value))

def adapter(method):
    assert method in CFG['method_ids']
    return importlib.import_module('experiments.' + method.lower() + '_adapter')

def configuration(environment, method):
    assert method in CFG['environments'][environment]['methods']
    module = adapter(method)
    return module.configuration(environment) if method == 'DQC' else module.configuration()

def seed(environment, method, replica, purpose, *extra):
    import numpy as np
    return int(np.random.SeedSequence([CFG['master_seed'], CFG['environments'][environment]['id'], CFG['method_ids'][method], replica, purpose, *extra]).generate_state(1)[0])

def decode_goal(observations, environment):
    import numpy as np
    x = np.asarray(observations, np.float32)
    n = (CFG['environments'][environment]['observation_dim'] - 19) // 4
    assert x.shape[-1] == 19 + 4 * n and np.isfinite(x).all()
    pair = x[..., 19:].reshape(*x.shape[:-1], n, 4)[..., :2]
    assert np.all(np.abs(pair.sum(-1) - 1) <= 1e-05)
    assert np.all(np.abs(pair[..., 0] - pair[..., 1]) >= 0.5)
    return np.argmax(pair, axis=-1).astype(np.float32)

def training_dir(environment, method, replica):
    return OUT / 'training' / environment / method / f'replica_{replica}'

def all_conditions():
    return [(e, m) for e, c in CFG['environments'].items() for m in c['methods']]

class BatchPrefetch:
    """Single producer preserves the exact original draw order and state."""

    def __init__(self, sampler, total, consumed=0, block=10):
        self.sampler = sampler
        self.total = total
        self.scheduled = consumed
        self.block = block
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self._schedule()

    def _make(self, count):
        batches = [self.sampler.sample() for _ in range(count)]
        return (batches, self.sampler.get_state())

    def _schedule(self):
        count = min(self.block, self.total - self.scheduled)
        self.future = self.pool.submit(self._make, count) if count else None
        self.scheduled += count

    def next(self):
        if self.future is None:
            raise StopIteration
        batches, state = self.future.result()
        self._schedule()
        return (batches, state)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

def finite(tree):
    import jax
    import numpy as np
    return all((np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(tree)))

def state_equal(a, b, atol=0):
    import jax
    import numpy as np
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=atol)

def load_model(environment, method, replica):
    import flax
    import jax
    import numpy as np
    info = read(training_dir(environment, method, replica) / 'summary.json')
    assert info['complete'] and info['updates'] == CFG['training']['updates']
    saved = read_pickle(info['checkpoint'])
    c = CFG['environments'][environment]
    n = (c['observation_dim'] - 19) // 4
    example = dict(observations=np.zeros((1, c['observation_dim']), np.float32), actions=np.zeros((1, c['action_dim']), np.float32))
    if method == 'DQC':
        example.update(high_value_goals=np.zeros((1, n), np.float32), high_value_action_chunks=np.zeros((1, info['config']['backup_horizon'] * c['action_dim']), np.float32))
    model = adapter(method).create(info['initialization_seed'], example, info['config'])
    template = model.replace(network=model.network.replace(opt_state=None))
    model = flax.serialization.from_state_dict(template, saved['state'])
    assert saved['params_only'] and saved['updates'] == info['updates']
    return (jax.device_put(model), info)

def inference_goals(goals, environment, method):
    return decode_goal(goals, environment) if method == 'DQC' else goals

def policy_batch(model, observations, goals, keys, method):
    """Size one uses the exact scalar upstream kernel, not vmap(size=1)."""
    fn = adapter(method).action
    if len(observations) == 1:
        return fn(model, observations[0], goals[0], keys[0])[None, :]
    return fn(model, observations, goals, keys)

class ChunkBuffer:
    """Consume a whole policy chunk, clearing it at native termination."""

    def __init__(self, width):
        self.width = width
        self.pending = deque()

    def set(self, actions):
        import numpy as np
        x = np.asarray(actions, np.float32)
        assert x.size and x.size % self.width == 0 and np.isfinite(x).all()
        assert not self.pending
        self.pending.extend(x.reshape(-1, self.width))

    def take(self):
        return self.pending.popleft()

    def stop(self):
        self.pending.clear()

def save_csv(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wt', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
from functools import partial
from types import SimpleNamespace
from experiments.evaluation_cache import evaluation_root

def reference():
    from experiments import play_baselines as common
    environments = CFG['environments']
    return SimpleNamespace(raw_arrays=partial(common.raw_arrays, environments=environments), tasks_for=partial(common.tasks_for, environments=environments), reset_episode=partial(common.reset_episode, environments=environments), check_endpoint=partial(common.check_endpoint, environments=environments), make_environment=common.make_environment)

def tasks_for(environment, shard):
    return reference().tasks_for(environment, shard)

def raw_arrays(environment, method):
    import numpy as np
    arrays = reference().raw_arrays(environment)
    if method == 'DQC':
        path = (ROOT / CFG['environments'][environment]['dataset']).resolve()
        with np.load(path) as data:
            states = np.asarray(data['button_states'], np.float32)
        n = (arrays['observations'].shape[-1] - 19) // 4
        assert states.shape == (len(arrays['observations']), n)
        for lo in range(0, len(states), 100000):
            np.testing.assert_array_equal(states[lo:lo + 100000], decode_goal(arrays['observations'][lo:lo + 100000], environment))
        arrays['oracle_reps'] = states
    return arrays

def new_model(environment, method, replica, purpose=0):
    cfg = configuration(environment, method)
    mod = adapter(method)
    sampler = mod.make_sampler(raw_arrays(environment, method), cfg, seed(environment, method, replica, 2 + purpose))
    model = mod.create(seed(environment, method, replica, 1 + purpose), sampler.sample(1), cfg)
    return (model, sampler, cfg)

def train(environment, method, replica):
    import flax
    import jax
    import numpy as np
    assert 0 <= replica < CFG['replicas']
    if CFG.get('enforce_device_placement', True):
        if jax.default_backend() != 'gpu':
            raise RuntimeError('The formal training protocol requires a GPU')
        p = read(OUT / 'preflight' / environment / method / 'summary.json')
        assert p['complete'] and p['passed']
    folder = training_dir(environment, method, replica)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final, rolling, summary = (folder / 'checkpoint.pkl.gz', folder / 'rolling.pkl.gz', folder / 'summary.json')
        if summary.exists():
            info = read(summary)
            assert info['complete'] and info['updates'] == CFG['training']['updates']
            return
        model, sampler, cfg = new_model(environment, method, replica)
        total = CFG['training']['updates']
        step = 0
        prior = 0.0
        attempt = 1
        record = dict(environment=environment, method=method, replica=replica, config=jsonable(cfg), initialization_seed=seed(environment, method, replica, 1), sampling_seed=seed(environment, method, replica, 2), total_updates=total, backend=jax.default_backend(), cpu_affinity=sorted(os.sched_getaffinity(0)), fresh_initialization=True)
        source = final if final.exists() else rolling if rolling.exists() else None
        if source:
            saved = read_pickle(source)
            for key in ('environment', 'method', 'replica', 'config', 'total_updates'):
                assert saved[key] == record[key], key
            if saved['params_only']:
                model = model.replace(network=model.network.replace(opt_state=None))
            model = flax.serialization.from_state_dict(model, saved['state'])
            model = jax.device_put(model)
            sampler.set_state(saved['sampler_rng'])
            step = saved['updates']
            prior = saved['wall_seconds']
            attempt = saved['attempt'] + 1
            if source == final:
                assert step == total and saved['params_only']
        started = last_time = time.monotonic()
        initial = last_step = step
        consumed_state = sampler.get_state()
        write(folder / 'config.json', record)

        def save(path, params_only=False):
            state = flax.serialization.to_state_dict(jax.device_get(model))
            if params_only:
                state['network']['opt_state'] = None
            value = dict(record, state=state, updates=step, attempt=attempt, params_only=params_only, sampler_rng=consumed_state, wall_seconds=prior + time.monotonic() - started)
            save_pickle(path, value)
            return value
        prefetch = BatchPrefetch(sampler, total, step, CFG['training']['prefetch_batches'])
        try:
            with (folder / 'train.jsonl').open('a') as stream:
                while step < total:
                    batches, after_state = prefetch.next()
                    for batch in batches:
                        model, metrics = model.update(batch)
                        step += 1
                    consumed_state = after_state
                    if step % CFG['training']['log_interval'] == 0 or step == total:
                        values = {k: float(x) for k, x in jax.device_get(metrics).items()}
                        assert all((np.isfinite(x) for x in values.values()))
                        now = time.monotonic()
                        row = dict(updates=step, attempt=attempt, wall_seconds=prior + now - started, interval_updates_per_second=(step - last_step) / max(now - last_time, 1e-06), interval_includes_compilation=last_step == initial, updated_at=time.time(), **values)
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                        stream.flush()
                        write(folder / 'status.json', dict(record, complete=False, **row))
                        print(json.dumps(row), flush=True)
                        last_time = now
                        last_step = step
                    if step % CFG['training']['checkpoint_interval'] == 0 and step < total:
                        save(rolling)
        finally:
            prefetch.close()
        assert step == total and int(model.network.step) == total + 1
        assert finite(model.network.params)
        if not final.exists():
            save(final, params_only=True)
        value = read_pickle(final)
        state_equal(flax.serialization.to_state_dict(jax.device_get(model.network.params)), value['state']['network']['params'])
        result = dict(record, complete=True, updates=step, checkpoint=str(final), checkpoint_bytes=final.stat().st_size, wall_seconds=prior + time.monotonic() - started, attempts=attempt, optimizer_retained=False, network_step=int(model.network.step), completed_at=time.time())
        write(summary, result)
        write(folder / 'status.json', result)
        rolling.unlink(missing_ok=True)

def fixed_inputs(environment, count):
    import numpy as np
    c = CFG['environments'][environment]
    observations = []
    goals = []
    if environment == 'scene':
        for reset in range(20):
            for task in range(1, 6):
                row = read(ROOT / c['reference_root'] / f'task_{task}' / f'episode_{46000 + reset}.json')
                observations.append(row['initial_observation'])
                goals.append(row['raw_goal'])
    else:
        for shard in (0, 1):
            for task in tasks_for(environment, shard):
                with np.load(ROOT / c['reset_root'] / task['panel'] / f"task_{task['task']:03d}.npz") as d:
                    observations.extend(d['observations'])
                    goals.extend(d['goals'])
    indices = np.linspace(0, len(observations) - 1, count, dtype=int)
    return (np.asarray(observations, np.float32)[indices], np.asarray(goals, np.float32)[indices])

def evaluation_batch_size(backend, gate):
    expected = 'cpu' if gate['cpu_eligible'] else 'gpu'
    if CFG.get('enforce_device_placement', True) and backend != expected:
        raise RuntimeError(f'The formal device check requires {expected}, got {backend}')
    return gate['gpu_batch_size'] if backend == 'gpu' else gate['cpu_batch_size']

def evaluate(environment, method, replica, shard):
    import jax
    import numpy as np
    common = reference()
    cfg = CFG['environments'][environment]
    model, info = load_model(environment, method, replica)
    tasks = tasks_for(environment, shard)
    if CFG.get('enforce_device_placement', True):
        profile = OUT / 'device_check' / environment / method / f'replica_{replica}' / 'summary.json'
    else:
        profile = ROOT / 'examples/baseline_execution' / environment / method / f'replica_{replica}.json'
    gate = read(profile)
    assert gate['complete']
    backend = jax.default_backend()
    size = evaluation_batch_size(backend, gate)
    chunk = configuration(environment, method).get('policy_chunk_size', 1)
    root = evaluation_root(OUT, 'chunked_baselines')
    folder = root / 'evaluation' / environment / method / f'replica_{replica}' / f'shard_{shard}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = dict(environment=environment, method=method, replica=replica, shard=shard, horizon=cfg['horizon'], resets=CFG['evaluation']['resets_per_task'], chunk_size=chunk, inference_batch_size=size, backend=backend, matrix_precision='highest', tasks=[dict(panel=t['panel'], task=t['task']) for t in tasks])
        settings_file = folder / 'settings.json'
        if settings_file.exists():
            assert read(settings_file) == settings
        else:
            write(settings_file, settings)
        if (folder / 'summary.json').exists():
            old = read(folder / 'summary.json')
            assert old['complete']
            return
        pending = deque()
        records = []
        for task in tasks:
            for reset in range(settings['resets']):
                file = folder / 'episodes' / f"{task['panel']}_{task['task']:03d}_{reset:02d}.json"
                if file.exists():
                    row = read(file)
                    assert not row['error']
                    records.append(row)
                else:
                    pending.append((task, reset, file))
        envs = [common.make_environment(environment) for _ in range(size)]
        slots = [None] * size
        started = time.monotonic()

        def fill(i):
            if not pending:
                slots[i] = None
                return
            task, reset, file = pending.popleft()
            obs, goal, rs, ac = common.reset_episode(envs[i], environment, task, reset)
            ps = seed(environment, method, replica, 3, 1 if task['panel'] == 'official' else 2, task['task'], reset)
            slots[i] = dict(task=task, reset=reset, file=file, obs=obs, goal=goal, reset_seed=rs, action_space_seed=ac, policy_seed=ps, actions=0, policy_calls=0, buffer=ChunkBuffer(cfg['action_dim']))
        workers = min(2, len(os.sched_getaffinity(0)))
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            for i in range(size):
                fill(i)
            while any((s is not None for s in slots)):
                need = [i for i, s in enumerate(slots) if s is not None and (not s['buffer'].pending)]
                if need:
                    padded = need + [need[0]] * (size - len(need))
                    obs = np.stack([slots[i]['obs'] for i in padded])
                    goals = inference_goals(np.stack([slots[i]['goal'] for i in padded]), environment, method)
                    keys = np.stack([np.asarray(jax.random.fold_in(jax.random.PRNGKey(slots[i]['policy_seed']), slots[i]['actions'])) for i in padded])
                    chunks = np.asarray(policy_batch(model, obs, goals, keys, method))
                    assert chunks.shape == (size, chunk * cfg['action_dim']) and np.isfinite(chunks).all()
                    for j, i in enumerate(need):
                        slots[i]['buffer'].set(chunks[j])
                        slots[i]['policy_calls'] += 1
                active = [i for i, s in enumerate(slots) if s is not None]
                actions = [slots[i]['buffer'].take() for i in active]

                def step(pair):
                    i, a = pair
                    return envs[i].step(np.clip(a, -1, 1))
                outcomes = list(pool.map(step, zip(active, actions))) if workers > 1 else [step(x) for x in zip(active, actions)]
                for i, outcome in zip(active, outcomes):
                    s = slots[i]
                    obs, _, terminal, truncated, data = outcome
                    s['actions'] += 1
                    s['obs'] = np.asarray(obs, np.float32)
                    assert np.isfinite(s['obs']).all()
                    success = bool(data['success'])
                    if not (success or terminal or truncated or (s['actions'] >= cfg['horizon'])):
                        continue
                    public = common.check_endpoint(environment, envs[i], s['task'], s['obs'], s['goal'], success)
                    s['buffer'].stop()
                    count = s['actions']
                    row = dict(environment=environment, method=method, replica=replica, panel=s['task']['panel'], task=s['task']['task'], rank=s['task'].get('rank', ''), reset=s['reset'], reset_seed=s['reset_seed'], action_space_seed=s['action_space_seed'], policy_seed=s['policy_seed'], official_success=int(success), public_success=int(public), actions=count, first_success_step=count if success else '', C_H=count if success else cfg['horizon'], baseline_calls=count, policy_calls=s['policy_calls'], chunk_size=chunk, parent_calls=0, actor_calls=0, error='')
                    assert row['policy_calls'] == (count + chunk - 1) // chunk
                    write(s['file'], row)
                    records.append(row)
                    write(folder / 'status.json', dict(episodes=len(records), updated_at=time.time(), complete=False))
                    fill(i)
        finally:
            pool.shutdown(wait=True)
            for env in envs:
                env.close()
        records.sort(key=lambda r: (r['panel'], int(r['task']), int(r['reset'])))
        assert len(records) == len(tasks) * settings['resets'] and all((not r['error'] for r in records))
        save_csv(folder / 'episodes.csv.gz', records)
        result = dict(settings, complete=True, episodes=len(records), errors=0, successes=sum((r['official_success'] for r in records)), mean_C_H=float(np.mean([r['C_H'] for r in records])), wall_seconds=time.monotonic() - started, completed_at=time.time())
        write(folder / 'summary.json', result)
        write(folder / 'status.json', result)
