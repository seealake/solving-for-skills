"""Prepare one Puzzle board and evaluate a single actor with either selector."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import csv
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[1])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
import gzip
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
for _thread_key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_thread_key, '1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = Path(__file__).resolve()
CONFIG_PATH = SCRIPT.with_name('puzzle_skill_iql_config.json')
CFG = json.loads(CONFIG_PATH.read_text())
OUT = ROOT / CFG['output']
OLD = ROOT / 'results/puzzle_evaluation' if (ROOT / 'results/puzzle_evaluation').exists() else ROOT / 'examples/puzzle_evaluation'

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)

def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with gzip.open(temporary, 'wb', compresslevel=1) as stream:
        pickle.dump(value, stream, protocol=5)
    temporary.replace(path)

def read_pickle(path):
    with gzip.open(path, 'rb') as stream:
        return pickle.load(stream)

def checkpoint_write_bytes(value):
    """Conservative bytes for this atomic temporary file, without a fixed reserve."""

    def size(x):
        if isinstance(x, dict):
            return sum((size(v) for v in x.values()))
        if isinstance(x, (list, tuple)):
            return sum((size(v) for v in x))
        return int(getattr(x, 'nbytes', 0))
    resources = CFG['resources']
    return int(np.ceil(size(value) * resources['checkpoint_write_safety_factor'])) + int(resources['checkpoint_metadata_allowance_mib'] * (1 << 20))

def seed(environment, purpose, replica=0, *extra):
    return int(np.random.SeedSequence([CFG['master_seed'], CFG['environments'][environment]['id'], purpose, replica, *extra]).generate_state(1)[0])

def source_dir(environment):
    return ROOT / 'results/puzzle_data' / environment

def unpack(masks, n):
    return (np.asarray(masks, np.uint32)[..., None] >> np.arange(n, dtype=np.uint32) & 1).astype(np.float32)

def pack(bits):
    bits = np.asarray(bits, np.uint32)
    return (bits * (np.uint32(1) << np.arange(bits.shape[-1], dtype=np.uint32))).sum(-1, dtype=np.uint32)

def decode(observations, n):
    obs = np.asarray(observations)
    if obs.shape[-1] != 19 + 4 * n or not np.isfinite(obs).all():
        raise ValueError('Invalid public observation dimension or nonfinite value')
    pairs = obs[..., 19:].reshape(*obs.shape[:-1], n, 4)[..., :2]
    if np.max(np.abs(pairs.sum(-1) - 1)) > 1e-05 or np.any(np.abs(pairs[..., 0] - pairs[..., 1]) < 0.5):
        raise ValueError('Invalid public semantic pairs')
    return np.argmax(pairs, -1).astype(np.uint8)

def public_dataset(environment):
    manifest_path = source_dir(environment) / 'data_description.json'
    manifest = json.loads(manifest_path.read_text())
    return (Path(manifest['dataset_path']), manifest)

def sample_goal_rows(rng, anchors, starts, ends, probabilities, gamma, geometric):
    cur, future, random_weight = probabilities
    assert np.isclose(cur + future + random_weight, 1.0)
    size = len(anchors)
    random = starts + (rng.random(size) * (ends - starts + 1)).astype(np.int64)
    if geometric:
        traj = np.minimum(anchors + rng.geometric(1 - gamma, size), ends)
    else:
        w = rng.random(size)
        traj = np.round(np.minimum(anchors + 1, ends) * w + ends * (1 - w)).astype(np.int64)
    goal = np.where(rng.random(size) < future / (1 - cur), traj, random)
    return np.where(rng.random(size) < cur, anchors, goal).astype(np.int64)

def macro_targets(semantics, anchors, endpoints, goals, gamma):
    hit_start = semantics[anchors] == semantics[goals]
    hit_end = semantics[endpoints] == semantics[goals]
    duration = np.where(hit_start, 0, endpoints - anchors).astype(np.int32)
    next_rows = np.where(hit_start, anchors, endpoints)
    return dict(next_rows=next_rows, durations=duration, rewards=(-(1 - gamma ** duration) / (1 - gamma)).astype(np.float32), masks=(~(hit_start | hit_end)).astype(np.float32), discounts=(gamma ** duration).astype(np.float32))

class FullPlayData:

    def __init__(self, environment, rng=None):
        self.environment = environment
        self.rng = rng or np.random.default_rng(0)
        target = OUT / 'data' / environment
        self.meta = json.loads((target / 'metadata.json').read_text())
        self.n = self.meta['effect_dim']
        self.audit = Counter()
        with np.load(self.meta['raw_dataset']) as raw:
            self.obs = raw['observations']
        self.sem = np.load(target / 'semantics.npy', mmap_mode='r')
        with np.load(target / 'events.npz') as events:
            self.events = {k: events[k] for k in events}
        with np.load(target / 'dictionary.npz') as dictionary:
            self.prototypes = dictionary['prototypes']

    def sample(self, size):
        rng = self.rng
        e = self.events
        cfg = CFG['training']
        gamma = cfg['discount']
        labels = rng.integers(self.n, size=size)
        offsets = e['effect_offsets']
        idx = offsets[labels] + (rng.random(size) * (offsets[labels + 1] - offsets[labels])).astype(np.int64)
        anchors = e['starts'][idx]
        endpoints = e['ends'][idx]
        episode = e['episodes'][idx]
        starts = e['episode_starts'][episode]
        ends = e['episode_ends'][episode]
        goals = sample_goal_rows(rng, anchors, starts, ends, cfg['value_goal_probabilities'], gamma, False)
        actor_goals = sample_goal_rows(rng, anchors, starts, ends, cfg['actor_goal_probabilities'], gamma, True)
        target = macro_targets(self.sem, anchors, endpoints, goals, gamma)
        assert np.array_equal(labels, e['labels'][idx])
        assert np.all(anchors >= starts) and np.all(endpoints <= ends)
        assert np.all((endpoints - anchors >= 1) & (endpoints - anchors <= cfg['macro_horizon']))
        for rows in (goals, actor_goals):
            assert np.all((rows >= starts) & (rows <= ends))
        assert np.array_equal(self.sem[endpoints] ^ self.sem[anchors], pack(self.prototypes)[labels])
        batch = dict(observations=self.obs[anchors], effects=self.prototypes[labels].astype(np.float32), labels=labels, value_goals=unpack(self.sem[goals], self.n), actor_goals=unpack(self.sem[actor_goals], self.n), next_observations=self.obs[target['next_rows']], **{k: target[k] for k in ('rewards', 'masks', 'discounts')})
        self.audit.update(batches=1, examples=size, macro_actions=int(target['durations'].sum()), semantic_goal_hits=int(np.count_nonzero(target['masks'] == 0)))
        return batch

def initialize_iql(model_seed, prototypes, observation_dim, action_dim=5):
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    from experiments.composition_models import SkillIQL, EffectPolicy, CONFIGS
    from third_party.horizon_reduction.utils.flax_utils import ModuleDict, TrainState
    from third_party.horizon_reduction.utils.networks import GCValue
    cfg = copy.deepcopy(CONFIGS['iql'])
    wanted = CFG['training']
    for name in ('discount', 'expectile', 'alpha', 'tau', 'weight_cap', 'batch_size', 'updates'):
        assert cfg[name] == wanted[name], name
    assert cfg['lr'] == wanted['learning_rate']
    for name in ('actor_hidden_dims', 'value_hidden_dims', 'effect_embedding_dims'):
        assert list(cfg[name]) == wanted[name]
    n = len(prototypes)
    obs = jnp.zeros((1, observation_dim), jnp.float32)
    goals = jnp.zeros((1, n), jnp.float32)
    key, init_key = jax.random.split(jax.random.PRNGKey(model_seed))
    value = GCValue(hidden_dims=(1024,) * 4, layer_norm=True, num_ensembles=1)
    critic = GCValue(hidden_dims=(1024,) * 4, layer_norm=True, num_ensembles=2)
    modules = ModuleDict(dict(value=value, critic=critic, target_critic=copy.deepcopy(critic), actor=EffectPolicy()))
    effects = jnp.asarray(prototypes, jnp.float32)
    params = modules.init(init_key, value=(obs, goals), critic=(obs, goals, goals), target_critic=(obs, goals, goals), actor=(obs, goals, effects))['params']
    params['modules_target_critic'] = params['modules_critic']
    network = TrainState.create(modules, params, tx=optax.adam(cfg['lr']))
    return SkillIQL(rng=key, network=network, config=flax.core.FrozenDict(cfg), effects=effects)

class LocalExecutor:
    """Dimension-general form of the frozen H/R parent-free executor."""

    def __init__(self, actor, prototypes, goal, cursor, inverse=None, selector=None, action_dim=5):
        assert (inverse is None) != (selector is None)
        self.actor = actor
        self.prototypes = prototypes
        self.n = len(prototypes)
        self.goal = np.asarray(goal, np.uint8)
        self.cursor = cursor
        self.inverse = inverse
        self.selector = selector
        self.action_dim = action_dim
        self.active = None
        self.age = 0
        self.steps = 0
        self.previous = None
        self.previous_source = None
        self.start = None
        self.begin = 0
        self.queue = []
        self.failed = set()
        self.options = []
        self.actor_calls = 0
        self.selector_calls = 0
        self.zero_actions = 0

    def close(self, current, reason):
        self.options.append(dict(invocation=len(self.options), requested=int(self.active), start_step=self.begin, end_step=self.steps, actions=self.age, termination=reason, start_bits=''.join(map(str, self.start)), end_bits=''.join(map(str, current)), realized_effect=''.join(map(str, self.start ^ current)), requested_effect_realized=int(np.array_equal(self.start ^ current, self.prototypes[self.active]))))
        if reason == 'timeout':
            self.failed.add(self.active)
            if self.queue:
                self.queue.append(self.queue.pop(0))
        elif reason == 'event':
            self.failed.clear()
            self.queue = []
        self.active = None
        self.age = 0

    def action(self, obs, done=False):
        current = decode(obs, self.n)
        changed = self.previous is not None and (not np.array_equal(current, self.previous))
        self.previous = current.copy()
        if self.previous_source == 'zero' and changed:
            self.queue = []
            self.failed.clear()
        if self.active is not None:
            if changed:
                self.close(current, 'event')
            elif self.age >= CFG['evaluation']['option_horizon']:
                self.close(current, 'timeout')
                if not done and (not np.array_equal(current, self.goal)):
                    self.steps += 1
                    self.zero_actions += 1
                    self.previous_source = 'zero'
                    return np.zeros(self.action_dim, np.float32)
        if done or np.array_equal(current, self.goal):
            if self.active is not None:
                self.close(current, 'episode-end-noevent')
            return None
        if self.active is None:
            if self.inverse is not None:
                if not self.queue:
                    useful = np.flatnonzero(self.inverse @ (current ^ self.goal) & 1)
                    self.queue = sorted(map(int, useful), key=lambda j: (j - self.cursor) % self.n)
                if not self.queue:
                    raise RuntimeError('Nonterminal state with no algebraic residual')
                chosen = self.queue[0]
            else:
                scores = np.asarray(self.selector(obs, self.goal.astype(np.float32)))
                self.selector_calls += 1
                if scores.shape != (self.n,) or not np.all(np.isfinite(scores)):
                    raise FloatingPointError('Invalid selector output')
                if len(self.failed) == self.n:
                    self.failed.clear()
                available = [j for j in range(self.n) if j not in self.failed]
                chosen = max(available, key=lambda j: (float(scores[j]), -j))
            self.active = chosen
            self.begin = self.steps
            self.start = current.copy()
            self.age = 0
        action = np.asarray(self.actor(obs, self.prototypes[self.active].astype(np.float32)))
        if action.shape != (self.action_dim,) or not np.all(np.isfinite(action)):
            raise FloatingPointError('Invalid local action')
        self.steps += 1
        self.age += 1
        self.actor_calls += 1
        self.previous_source = 'actor'
        return np.clip(action, -1, 1)

def training_dir(environment, replica, development=False):
    return OUT / ('development_training' if development else 'training') / environment / f'replica_{replica}'

def train(environment, replica, development_updates=0):
    import flax
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision', 'highest')
    assert 0 <= replica < CFG['replicas']
    assert not development_updates or 0 < development_updates <= CFG['training']['development_updates_maximum']
    total = development_updates or CFG['training']['updates']
    development = bool(development_updates)
    folder = training_dir(environment, replica, development)
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = folder / 'checkpoint.pkl.gz'
    summary_file = folder / 'summary.json'
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        assert summary['complete'] and summary['updates'] == total
        return
    model_seed = seed(environment, 1052 if development else 52, replica)
    sampler_seed = seed(environment, 1152 if development else 152, replica)
    rng = np.random.default_rng(sampler_seed)
    data = FullPlayData(environment, rng)
    model = initialize_iql(model_seed, data.prototypes, data.meta['observation_dim'])
    updates = 0
    prior = 0.0
    attempt = 1
    config = dict(kind='iql', environment=environment, replica=replica, seed=model_seed, sampler_seed=sampler_seed, development=development, config=CFG['training'], backend=jax.default_backend(), actor_seed=CFG['actor_seeds'][replica])
    if checkpoint.exists():
        saved = read_pickle(checkpoint)
        for key in ('environment', 'replica', 'seed', 'sampler_seed', 'development'):
            assert saved[key] == config[key], key
        assert saved['total_updates'] == total
        updates = saved['updates']
        prior = saved['wall_seconds']
        attempt = saved['attempt'] + 1
        rng.bit_generator.state = saved['sampler_rng']
        data.audit.update(saved['data_audit'])
        if saved['params_only']:
            assert updates == total
            params = flax.serialization.from_state_dict(model.network.params, saved['params'])
            model = model.replace(network=model.network.replace(params=jax.device_put(params), step=saved['network_step']), rng=jax.device_put(saved['agent_rng']))
        else:
            model = flax.serialization.from_state_dict(model, saved['agent'])

    @jax.jit
    def block(agent, batches):
        agent, info = jax.lax.scan(lambda m, b: m.update(b), agent, batches)
        return (agent, jax.tree_util.tree_map(lambda v: v.mean(0), info))
    began = time.monotonic()
    initial = updates
    write(folder / 'config.json', config)

    def save():
        final = updates == total
        value = dict(config, updates=updates, total_updates=total, wall_seconds=prior + time.monotonic() - began, attempt=attempt, sampler_rng=rng.bit_generator.state, data_audit=dict(data.audit), params_only=final, network_step=int(model.network.step))
        if final:
            value.update(params=flax.serialization.to_state_dict(jax.device_get(model.network.params)), agent_rng=np.asarray(model.rng))
        else:
            value['agent'] = flax.serialization.to_state_dict(jax.device_get(model))
        required = checkpoint_write_bytes(value)
        available = shutil.disk_usage(OUT).free
        if available < required:
            raise OSError(f'Atomic checkpoint needs approximately {required} bytes; {available} bytes available')
        atomic_pickle(checkpoint, value)
    with (folder / 'train.csv').open('a', newline='') as stream:
        writer = None
        while updates < total:
            count = min(CFG['training']['scan_steps'], total - updates)
            samples = [data.sample(CFG['training']['batch_size']) for _ in range(count)]
            batches = {k: np.stack([b[k] for b in samples]) for k in samples[0]}
            model, info = block(model, {k: jnp.asarray(v) for k, v in batches.items()})
            updates += count
            if updates % CFG['training']['log_interval'] == 0 or updates == total:
                metrics = {k: float(v) for k, v in jax.device_get(info).items()}
                assert all((np.isfinite(v) for v in metrics.values()))
                elapsed = prior + time.monotonic() - began
                row = dict(attempt=attempt, updates=updates, wall_seconds=elapsed, updates_per_second=(updates - initial) / max(time.monotonic() - began, 1e-06), **metrics)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if stream.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                stream.flush()
                write(folder / 'status.json', dict(config, complete=False, **row, updated_at=time.time()))
                print(json.dumps(row), flush=True)
            if updates % CFG['training']['checkpoint_interval'] == 0 or updates == total:
                save()
    assert updates == total and int(model.network.step) == total + 1
    if not checkpoint.exists() or not read_pickle(checkpoint)['params_only']:
        save()
    summary = dict(config, complete=True, updates=updates, checkpoint=str(checkpoint), params_only=True, optimizer_retained=False, network_step=int(model.network.step), attempts=attempt, wall_seconds=prior + time.monotonic() - began, checkpoint_bytes=checkpoint.stat().st_size, data_audit=dict(data.audit))
    write(summary_file, summary)
    write(folder / 'status.json', summary)
    print('TRAIN_COMPLETE', environment, replica, updates, flush=True)

def load_iql(environment, replica):
    import flax
    import jax
    folder = training_dir(environment, replica)
    summary = json.loads((folder / 'summary.json').read_text())
    assert summary['complete'] and summary['updates'] == CFG['training']['updates']
    saved = read_pickle(summary['checkpoint'])
    assert saved['params_only'] and 'agent' not in saved
    with np.load(OUT / 'data' / environment / 'dictionary.npz') as d:
        prototypes = d['prototypes']
    model = initialize_iql(saved['seed'], prototypes, 19 + 4 * len(prototypes))
    params = flax.serialization.from_state_dict(model.network.params, saved['params'])
    model = model.replace(network=model.network.replace(params=jax.device_put(params), opt_state=None), rng=jax.device_put(saved['agent_rng']))
    return (model, summary)

def tasks_for(environment, panel, shard):
    tasks = json.loads((OLD / 'tasks' / environment / 'variant_0/tasks.json').read_text())
    tasks = [t for t in tasks if t['panel'] == panel]
    assert len(tasks) == CFG['evaluation']['panels'][panel]
    if panel == 'official':
        assert shard == 0
    else:
        span = CFG['evaluation']['fresh_tasks_per_shard']
        assert 0 <= shard < 12
        tasks = tasks[shard * span:(shard + 1) * span]
    return tasks

def csv_gz(path, rows):
    assert rows
    temporary = Path(path).with_name(Path(path).name + '.tmp')
    with gzip.open(temporary, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def crossed_difference(a, b, draws, rng, groups=None):
    """model x task x reset x endpoint; shared actor and reset axes."""
    assert a.shape == b.shape and a.shape[0] == 8 and (a.shape[2] == 20)
    estimate = (a - b).mean((0, 1, 2))
    distribution = np.empty((draws, a.shape[-1]))
    for i in range(draws):
        models = rng.integers(8, size=8)
        tasks = np.arange(a.shape[1]) if groups is None else np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        resets = rng.integers(20, size=(len(tasks), 20))
        av = a[models][:, tasks]
        bv = b[models][:, tasks]
        indices = np.broadcast_to(resets[None, :, :, None], av.shape)
        distribution[i] = (np.take_along_axis(av, indices, 2) - np.take_along_axis(bv, indices, 2)).mean((0, 1, 2))
    interval = np.quantile(distribution, [0.025, 0.975], axis=0)
    p = (1 + np.count_nonzero(np.abs(distribution - estimate) >= np.abs(estimate), axis=0)) / (draws + 1)
    return dict(estimate=estimate.tolist(), interval_95=interval.tolist(), centered_two_sided_p=p.tolist(), draws=draws)

def holm(values):
    values = np.asarray(values, float)
    order = np.argsort(values)
    adjusted = np.zeros(len(values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted.tolist()
from experiments.evaluation_cache import cached_task, completed_summary, evaluation_root

def read_actor(environment, replica):
    if not 0 <= replica < len(CFG['actor_seeds']):
        raise ValueError(f'Invalid actor replica: {replica}')
    actor_seed = CFG['actor_seeds'][replica]
    folder = ROOT / 'results/puzzle_actors' / environment / 'canonical' / f'seed_{actor_seed}'
    path = folder / 'training_summary.json'
    summary = json.loads(path.read_text())
    assert summary['complete'] and summary['steps'] == 20000 and (summary['batch_size'] == 256)
    assert summary['method'] == 'canonical' and summary['actor_seed'] == actor_seed
    assert summary['guard_artifact_opened'] is False
    assert summary['validation_npz_access_count'] == summary['policy_outcome_access_count'] == 0
    checkpoint = ROOT / summary['actor_only_checkpoint']['path']
    with checkpoint.open('rb') as stream:
        saved = pickle.load(stream)
    n = CFG['environments'][environment]['effects']
    assert saved['update_count'] == 20000 and saved['extension_seed'] == actor_seed
    assert saved['selector_parameters_present'] is False and saved['risk_parameters_present'] is False
    assert saved['spec']['effect_dim'] == n and saved['spec']['observation_dim'] == 19 + 4 * n
    record = dict(replica=replica, seed=actor_seed, checkpoint=str(checkpoint), summary=str(path), historical_actor_updates=20000, new_actor_updates=0)
    return (record, saved)

def prepare_environment(environment):
    target = OUT / 'data' / environment
    target.mkdir(parents=True, exist_ok=True)
    metadata = target / 'metadata.json'
    if metadata.exists():
        info = json.loads(metadata.read_text())
        for name in ('semantics.npy', 'events.npz', 'dictionary.npz'):
            if not (target / name).is_file():
                raise FileNotFoundError(target / name)
        return info
    started = time.monotonic()
    path, manifest = public_dataset(environment)
    n = CFG['environments'][environment]['effects']
    with np.load(path) as raw:
        obs = raw['observations']
        terminals = raw['terminals']
    assert obs.dtype == np.float32 and obs.shape[1] == 19 + 4 * n
    ends = np.flatnonzero(terminals).astype(np.int64)
    starts = np.r_[0, ends[:-1] + 1].astype(np.int64)
    assert len(ends) == CFG['environments'][environment]['episodes'] and ends[-1] == len(obs) - 1
    assert np.all(ends - starts == 1000), 'Unexpected original trajectory framing'
    with np.load(source_dir(environment) / 'effect_dictionary.npz') as dictionary:
        prototypes = dictionary['prototypes']
        inverse = dictionary['inverse']
    assert prototypes.shape == (n, n) and np.array_equal(inverse @ prototypes.T & 1, np.eye(n, dtype=np.uint8))
    lookup = {int(mask): j for j, mask in enumerate(pack(prototypes))}
    semantics = np.empty(len(obs), np.uint32)
    for lo in range(0, len(obs), 100000):
        semantics[lo:lo + 100000] = pack(decode(obs[lo:lo + 100000], n))
    del obs
    records = []
    per_effect = np.zeros(n, np.int64)
    for episode, (lo, hi) in enumerate(zip(starts, ends)):
        deltas = semantics[lo:hi] ^ semantics[lo + 1:hi + 1]
        previous = int(lo) - 1
        for local in np.flatnonzero(deltas):
            t = int(lo + local)
            label = lookup[int(deltas[local])]
            records.append((max(previous + 1, t - 47), t + 1, label, episode))
            per_effect[label] += 1
            previous = t
    records = np.asarray(records, np.int64)
    order = np.lexsort((records[:, 1], records[:, 2]))
    records = records[order]
    assert np.all(per_effect > 0)
    assert len(records) == sum(manifest['role_event_counts'].values())
    assert np.all(semantics[records[:, 0]] ^ semantics[records[:, 1]] == pack(prototypes)[records[:, 2]])
    fit_ids = np.array([row['trajectory_id'] for row in manifest['role_trajectories']['fit']])
    fit_rows = records[np.isin(records[:, 3], fit_ids)]
    with np.load(source_dir(environment) / 'fit_events.npz') as fit:
        expected = np.stack((fit['window_start'], fit['transition_index'] + 1, fit['true_label'], fit['trajectory_id']), 1)
    assert np.array_equal(fit_rows[np.argsort(fit_rows[:, 1])], expected[np.argsort(expected[:, 1])])
    np.save(target / 'semantics.npy', semantics)
    np.savez_compressed(target / 'events.npz', starts=records[:, 0], ends=records[:, 1], labels=records[:, 2].astype(np.int16), episodes=records[:, 3].astype(np.int32), effect_offsets=np.r_[0, per_effect.cumsum()], episode_starts=starts, episode_ends=ends)
    np.savez_compressed(target / 'dictionary.npz', prototypes=prototypes, inverse=inverse)
    info = dict(environment=environment, complete=True, raw_dataset=str(path), observation_dim=19 + 4 * n, action_dim=manifest['action_dim'], effect_dim=n, original_episodes=len(ends), original_rows=len(semantics), macros=len(records), per_effect_macros=per_effect.tolist(), max_macro_actions=int(np.max(records[:, 1] - records[:, 0])), selector_training_roles=CFG['training']['selector_training_roles'], role_episodes={k: len(v) for k, v in manifest['role_trajectories'].items()}, actor_guard_role=CFG['training']['actor_guard_role'], artificial_segment_cuts=False, matched_pair_restriction=False, plan_labels_used=False, actor_fit_events_preserved=True, raw_private_arrays_accessed=False, source_manifest=str(source_dir(environment) / 'data_description.json'), wall_seconds=time.monotonic() - started)
    write(metadata, info)
    return info

def load_actor(environment, replica):
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    from experiments.composition_models import LocalBC, LocalGCActor
    from third_party.horizon_reduction.utils.flax_utils import TrainState
    record, saved = read_actor(environment, replica)
    n = CFG['environments'][environment]['effects']
    spec = saved['spec']
    model = LocalGCActor(hidden_dims=tuple(spec['hidden_dims']), action_dim=spec['action_dim'], layer_norm=True, const_std=True)
    params = model.init(jax.random.PRNGKey(record['seed']), jnp.zeros((1, 19 + 4 * n)), jnp.zeros((1, n)))['params']
    params = flax.serialization.from_state_dict(params, saved['actor']['params'])
    network = TrainState.create(model, params, tx=optax.adam(spec['learning_rate']))
    return (LocalBC(network.replace(params=jax.device_put(params), opt_state=None)), record)

def evaluate(environment, method, replica, panel, shard):
    import jax
    from experiments.puzzle_execution import make_env
    from experiments.puzzle_evaluation_config import seed as original_seed, PANELS
    jax.config.update('jax_default_matmul_precision', 'highest')
    assert 0 <= replica < 8 and method in CFG['evaluation']['methods']
    actor, actor_binding = load_actor(environment, replica)
    selector = selector_binding = None
    if method == 'Skill-IQL':
        selector, selector_binding = load_iql(environment, replica)
    with np.load(OUT / 'data' / environment / 'dictionary.npz') as d:
        prototypes = d['prototypes']
        inverse = d['inverse']
    n = len(prototypes)
    tasks = tasks_for(environment, panel, shard)
    root = evaluation_root(OUT, 'puzzle_skill_iql')
    folder = root / 'evaluation' / environment / method / f'replica_{replica}' / panel / f'shard_{shard}'
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(environment=environment, method=method, replica=replica, panel=panel, shard=shard, task_ids=[t['task'] for t in tasks], resets=20, horizon=1000, parent_calls=0, recovery='one_zero_action_after_no_event_timeout', backend=jax.default_backend())
    with (folder / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / 'settings.json').exists():
            assert json.loads((folder / 'settings.json').read_text()) == settings
        else:
            write(folder / 'settings.json', settings)
        cached = {tid: cached_task(folder, tid, settings['resets']) for tid in settings['task_ids']}
        summary_file = folder / 'summary.json'
        summary = completed_summary(folder, len(tasks) * settings['resets'])
        if summary and all(cached.values()):
            return
        if summary_file.exists():
            write(summary_file, dict(settings, complete=False))
        started = time.monotonic()
        all_rows = []
        env = None
        try:
            for task in tasks:
                if cached[task['task']] is not None:
                    all_rows.extend(cached[task['task']])
                    continue
                if env is None:
                    env = make_env(environment)
                name = f"task_{task['task']:03d}"
                commit = folder / (name + '_complete.json')
                if commit.exists():
                    write(commit, dict(complete=False))
                with np.load(OLD / 'resets' / environment / 'variant_0' / panel / (name + '.npz')) as raw:
                    refs = {k: raw[k] for k in raw}
                episode_rows = []
                option_rows = []
                for reset in range(settings['resets']):
                    reset_seed = int(refs['reset_seeds'][reset])
                    action_seed = int(refs['action_seeds'][reset])
                    env.action_space.seed(action_seed)
                    obs, info = env.reset(seed=reset_seed, options={'task_info': {k: np.asarray(task[k], np.uint8) for k in ('init_button_states', 'goal_button_states')}})
                    obs = np.asarray(obs, np.float32)
                    goal = np.asarray(info['goal'], np.float32)
                    np.testing.assert_array_equal(obs, refs['observations'][reset])
                    np.testing.assert_array_equal(goal, refs['goals'][reset])
                    np.testing.assert_array_equal(decode(obs, n), task['init_button_states'])
                    np.testing.assert_array_equal(decode(goal, n), task['goal_button_states'])
                    cursor = int(np.random.default_rng(original_seed('cursor', environment, variant=0, panel=PANELS[panel], task=task['task'], reset=reset)).integers(n))
                    executor = LocalExecutor(actor.actions, prototypes, task['goal_button_states'], cursor, inverse=inverse if method == 'ALG-local' else None, selector=selector.scores if selector else None)
                    success = False
                    error = ''
                    steps = 0
                    for step in range(1000):
                        try:
                            action = executor.action(obs)
                            if action is None:
                                raise RuntimeError('Stopped without prior native success')
                            obs, _, terminated, truncated, info = env.step(action)
                            obs = np.asarray(obs, np.float32)
                            steps += 1
                            public = np.array_equal(decode(obs, n), task['goal_button_states'])
                            success = bool(info.get('success', False))
                            if public != success:
                                raise RuntimeError('Native and public success disagree')
                            if success or terminated or truncated or (steps == 1000):
                                executor.action(obs, done=True)
                                break
                        except Exception as exc:
                            error = f'{type(exc).__name__}: {exc}'
                            break
                    assert executor.actor_calls + executor.zero_actions == executor.steps
                    if not error:
                        assert executor.steps == steps
                    row = dict(environment=environment, method=method, replica=replica, panel=panel, task=int(task['task']), rank=int(task['rank']), reset=reset, reset_seed=reset_seed, action_space_seed=action_seed, initial_cursor=cursor, official_success=int(success and (not error)), actions=steps, C_H=steps if success and (not error) else 1000, error=error, actor_forwards=executor.actor_calls, selector_forwards=executor.selector_calls, zero_actions=executor.zero_actions, parent_calls=0, ORS_forwards=0, options=len(executor.options))
                    episode_rows.append(row)
                    for option in executor.options:
                        option_rows.append(dict(task=int(task['task']), reset=reset, **option))
                csv_gz(folder / (name + '_episodes.csv.gz'), episode_rows)
                files = [name + '_episodes.csv.gz']
                if option_rows:
                    csv_gz(folder / (name + '_options.csv.gz'), option_rows)
                    files.append(name + '_options.csv.gz')
                task_errors = sum((bool(r['error']) for r in episode_rows))
                write(commit, dict(complete=not task_errors, errors=task_errors))
                all_rows.extend(episode_rows)
        finally:
            if env is not None:
                env.close()
        errors = sum((bool(r['error']) for r in all_rows))
        summary = dict(settings, complete=not errors, episodes=len(all_rows), errors=errors, wall_seconds=time.monotonic() - started)
        if not errors:
            summary.update(success_rate=float(np.mean([int(r['official_success']) for r in all_rows])), mean_C_H=float(np.mean([float(r['C_H']) for r in all_rows])))
        write(summary_file, summary)
        if errors:
            raise RuntimeError(f'{errors} evaluation errors; inspect failed tasks before retrying')
        print('EVALUATION_COMPLETE', json.dumps(summary), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'train', 'evaluate'])
    p.add_argument('--environment', choices=list(CFG['environments']), default='puzzle_4x5')
    p.add_argument('--replica', type=int, choices=range(8), default=0)
    p.add_argument('--method', choices=CFG['evaluation']['methods'], default='ALG-local')
    p.add_argument('--panel', choices=['official', 'new_targets'], default='official')
    p.add_argument('--shard', type=int, default=0)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare_environment(a.environment)
    elif a.mode == 'train':
        train(a.environment, a.replica)
    else:
        evaluate(a.environment, a.method, a.replica, a.panel, a.shard)
if __name__ == '__main__':
    main()
