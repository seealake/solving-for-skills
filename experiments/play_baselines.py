"""Episode-aligned play data and paired reset helpers for baseline agents."""
import argparse
from collections import deque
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
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('MUJOCO_GL', 'egl')
CONFIG = Path(__file__).with_name('play_baselines_config.json')
CFG = json.loads(CONFIG.read_text())
OUT = ROOT / CFG['output']
REFERENCE = ROOT / 'third_party/ogbench_reference/impls'
PACKAGES = {'SHARSA': 'sharsa', 'LAVL': 'lavl'}

def configure(config_path):
    """Select a separate immutable experiment without editing a frozen config."""
    global CONFIG, CFG, OUT
    CONFIG = Path(config_path).resolve()
    CFG = json.loads(CONFIG.read_text())
    OUT = ROOT / CFG['output']
    assert CFG['dataset_regime'] in ('play', 'noisy')

def write_json(file, value):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(file.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(file)

def save_pickle(file, value):
    temporary = file.with_name(file.name + '.tmp')
    needed = int(array_bytes(value) * 1.05) + (1 << 20)
    if shutil.disk_usage(file.parent).free < needed:
        raise OSError(f'Atomic checkpoint needs at most {needed} bytes; existing checkpoint preserved')
    with gzip.open(temporary, 'wb', compresslevel=1) as stream:
        pickle.dump(value, stream, protocol=5)
    temporary.replace(file)

def array_bytes(value):
    if hasattr(value, 'nbytes'):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum((array_bytes(v) for v in value.values()))
    if isinstance(value, (tuple, list)):
        return sum((array_bytes(v) for v in value))
    if isinstance(value, (bytes, str)):
        return len(value)
    return 32

def as_json(value):
    return json.loads(json.dumps(value))

def check_condition(environment, method, replica=0):
    assert environment in CFG['environments']
    assert method in CFG['environments'][environment]['methods']
    assert 0 <= replica < CFG['replicas']

def seed(environment, method, replica, purpose, *extra):
    import numpy as np
    fields = [CFG['master_seed'], CFG['environments'][environment]['id'], CFG['method_ids'][method], replica, purpose, *extra]
    return int(np.random.SeedSequence(fields).generate_state(1)[0])

def agent_modules(method):
    if method in PACKAGES:
        base = f'third_party.{PACKAGES[method]}'
        return (importlib.import_module(f'{base}.agents.{method.lower()}'), importlib.import_module(f'{base}.utils.datasets'))
    sys.path.insert(0, str(REFERENCE))
    module = importlib.import_module('agents.' + method.lower())
    dataset = importlib.import_module('utils.datasets')
    assert Path(module.__file__).resolve().is_relative_to(REFERENCE)
    assert Path(dataset.__file__).resolve().is_relative_to(REFERENCE)
    return (module, dataset)

def configuration(method):
    module, _ = agent_modules(method)
    value = module.get_config().to_dict()
    value.update(CFG['overrides'][method])
    value.update(encoder=None, frame_stack=None)
    return value

def create(environment, method, initialization_seed, cfg=None):
    import numpy as np
    module, _ = agent_modules(method)
    cfg = dict(cfg or configuration(method))
    for key in ('actor_hidden_dims', 'value_hidden_dims'):
        if key in cfg:
            cfg[key] = tuple(cfg[key])
    c = CFG['environments'][environment]
    obs = np.zeros((1, c['observation_dim']), np.float32)
    actions = np.zeros((1, c['action_dim']), np.float32)
    cls = getattr(module, method + 'Agent')
    if method == 'SHARSA':
        return cls.create(initialization_seed, dict(observations=obs, actions=actions, high_actor_goals=obs), cfg)
    return cls.create(initialization_seed, obs, actions, cfg)

def make_sampler(environment, method, cfg):
    _, module = agent_modules(method)
    return getattr(module, cfg['dataset_class'])(module.Dataset.create(**raw_arrays(environment)), cfg)

def train_dir(environment, method, replica):
    return OUT / 'training' / environment / method / f'replica_{replica}'

def checkpoint_model(environment, method, info):
    import flax
    import jax
    model = create(environment, method, info['initialization_seed'], info['config'])
    checkpoint = Path(info['checkpoint'])
    with gzip.open(checkpoint, 'rb') as stream:
        saved = pickle.load(stream)
    params = flax.serialization.from_state_dict(model.network.params, saved['params'])
    return model.replace(network=model.network.replace(params=jax.device_put(params), opt_state=None), rng=jax.device_put(saved['rng']))

def action_function(method):
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')

    def one(model, obs, goal, key):
        if method == 'SHARSA':
            return model.sample_actions(obs, goal, seed=key)
        return model.sample_actions(obs, goal, seed=key, temperature=CFG['evaluation']['temperature'])

    @jax.jit
    def batch(model, obs, goals, keys):
        return jax.lax.map(lambda x: one(model, x[0], x[1], x[2]), (obs, goals, keys))
    return batch

def train(environment, method, replica):
    import flax
    import jax
    import numpy as np
    check_condition(environment, method, replica)
    dest = train_dir(environment, method, replica)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = dest / 'summary.json'
        final = dest / 'checkpoint.pkl.gz'
        rolling = dest / 'rolling.pkl.gz'
        if summary.exists():
            old = json.loads(summary.read_text())
            assert old['complete'] and old['updates'] == CFG['training']['updates']
            return old
        cfg = configuration(method)
        budget = CFG['training']
        total = budget['updates']
        init_seed = seed(environment, method, replica, 1)
        sampling_seed = seed(environment, method, replica, 2)
        np.random.seed(sampling_seed)
        sampler = make_sampler(environment, method, cfg)
        model = create(environment, method, init_seed, cfg)
        step = 0
        prior = 0.0
        attempt = 1
        if rolling.exists():
            with gzip.open(rolling, 'rb') as stream:
                saved = pickle.load(stream)
            assert saved['total_updates'] == total and saved['config'] == as_json(cfg)
            model = flax.serialization.from_state_dict(model, saved['state'])
            step = saved['updates']
            prior = saved['wall_seconds']
            attempt = saved['attempt'] + 1
            np.random.set_state(saved['numpy_rng'])
        record = dict(environment=environment, method=method, replica=replica, config=as_json(cfg), initialization_seed=init_seed, sampling_seed=sampling_seed, total_updates=total, backend=jax.default_backend(), cpu_affinity=sorted(os.sched_getaffinity(0)), old_weights_loaded=False, completed_from_fresh_initialization=True)
        write_json(dest / 'config.json', record)

        @jax.jit
        def block(agent, batches):
            agent, metrics = jax.lax.scan(lambda a, b: a.update(b), agent, batches)
            return (agent, jax.tree_util.tree_map(lambda x: x.mean(0), metrics))
        started = last_time = time.monotonic()
        first_step = last_step = step
        with (dest / 'train.jsonl').open('a') as stream:
            while step < total:
                count = min(budget['block_updates'], total - step)
                samples = [sampler.sample(cfg['batch_size']) for _ in range(count)]
                batches = {k: np.stack([b[k] for b in samples]) for k in samples[0]}
                model, metrics = block(model, batches)
                step += count
                if step % budget['log_interval'] == 0 or step == total:
                    values = {k: float(v) for k, v in jax.device_get(metrics).items()}
                    assert all((np.isfinite(v) for v in values.values())), values
                    now = time.monotonic()
                    status = dict(record, complete=False, updates=step, attempt=attempt, wall_seconds=prior + now - started, updates_per_second=(step - first_step) / max(now - started, 1e-06), interval_updates_per_second=(step - last_step) / max(now - last_time, 1e-06), updated_at=time.time(), **values)
                    stream.write(json.dumps(status) + '\n')
                    stream.flush()
                    write_json(dest / 'status.json', status)
                    print(json.dumps(status), flush=True)
                    last_time = now
                    last_step = step
                if step % budget['checkpoint_interval'] == 0 and step < total:
                    save_pickle(rolling, dict(record, updates=step, attempt=attempt, wall_seconds=prior + time.monotonic() - started, state=flax.serialization.to_state_dict(jax.device_get(model)), numpy_rng=np.random.get_state()))
        save_pickle(final, dict(record, updates=step, params=flax.serialization.to_state_dict(jax.device_get(model.network.params)), rng=np.asarray(model.rng)))
        result = dict(record, complete=True, updates=step, checkpoint=str(final), checkpoint_bytes=final.stat().st_size, optimizer_retained=False, attempts=attempt, wall_seconds=prior + time.monotonic() - started, completed_at=time.time())
        with gzip.open(final, 'rb') as stream:
            persisted = pickle.load(stream)
        restored_params = flax.serialization.from_state_dict(model.network.params, persisted['params'])
        for x, y in zip(jax.tree_util.tree_leaves(model.network.params), jax.tree_util.tree_leaves(restored_params)):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        write_json(summary, result)
        write_json(dest / 'status.json', result)
        rolling.unlink(missing_ok=True)
        return result

def make_environment(environment):
    if environment == 'scene':
        from experiments.scene_evaluate import make_env
        return make_env()
    from experiments.puzzle_execution import make_env
    return make_env(environment)

def evaluate(environment, method, replica, shard):
    import jax
    import numpy as np
    check_condition(environment, method, replica)
    tasks = tasks_for(environment, shard)
    c = CFG['environments'][environment]
    dest = OUT / 'evaluation' / environment / method / f'replica_{replica}' / f'shard_{shard}'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model_info = json.loads((train_dir(environment, method, replica) / 'summary.json').read_text())
        assert model_info['complete'] and model_info['updates'] == CFG['training']['updates']
        settings = dict(environment=environment, method=method, replica=replica, shard=shard, horizon=c['horizon'], tasks=[dict(panel=t['panel'], task=t['task']) for t in tasks], resets=CFG['evaluation']['resets_per_task'], inference_batch_size=CFG['evaluation']['scene_batch_size' if environment == 'scene' else 'puzzle_batch_size'], backend=jax.default_backend(), matrix_precision='highest', public_observations_only=True)
        settings_file = dest / 'settings.json'
        if settings_file.exists():
            assert json.loads(settings_file.read_text()) == settings
        else:
            write_json(settings_file, settings)
        if (dest / 'summary.json').exists():
            old = json.loads((dest / 'summary.json').read_text())
            assert old['complete']
            return old
        model = checkpoint_model(environment, method, model_info)
        actions_fn = action_function(method)
        pending = deque()
        records = []
        for task in tasks:
            for reset in range(settings['resets']):
                file = dest / 'episodes' / f"{task['panel']}_{task['task']:03d}_{reset:02d}.json"
                if file.exists():
                    row = json.loads(file.read_text())
                    assert not row['error']
                    records.append(row)
                else:
                    pending.append((task, reset, file))
        environments = [make_environment(environment) for _ in range(settings['inference_batch_size'])]
        slots = [None] * len(environments)
        started = time.monotonic()

        def fill(i):
            if not pending:
                slots[i] = None
                return
            task, reset, file = pending.popleft()
            obs, goal, rs, action_seed = reset_episode(environments[i], environment, task, reset)
            policy_seed = seed(environment, method, replica, 3, 1 if task['panel'] == 'official' else 2, task['task'], reset)
            slots[i] = dict(task=task, reset=reset, file=file, obs=obs, goal=goal, actions=0, reset_seed=rs, action_space_seed=action_seed, policy_seed=policy_seed, keys=np.asarray(jax.vmap(lambda t: jax.random.fold_in(jax.random.PRNGKey(policy_seed), t))(np.arange(c['horizon'], dtype=np.uint32))))
        try:
            for i in range(len(slots)):
                fill(i)
            while any((s is not None for s in slots)):
                example = next((s for s in slots if s is not None))
                observations = np.stack([(s or example)['obs'] for s in slots])
                goals = np.stack([(s or example)['goal'] for s in slots])
                keys = np.stack([(s or example)['keys'][(s or example)['actions']] for s in slots])
                action_batch = np.asarray(actions_fn(model, observations, goals, keys))
                for i, s in enumerate(slots):
                    if s is None:
                        continue
                    action = action_batch[i]
                    assert action.shape == (c['action_dim'],) and np.isfinite(action).all()
                    obs, _, terminated, truncated, info = environments[i].step(np.clip(action, -1, 1))
                    s['obs'] = np.asarray(obs, np.float32)
                    s['actions'] += 1
                    assert np.isfinite(s['obs']).all()
                    success = bool(info['success'])
                    if not (success or terminated or truncated or (s['actions'] >= c['horizon'])):
                        continue
                    public = check_endpoint(environment, environments[i], s['task'], s['obs'], s['goal'], success)
                    row = dict(environment=environment, method=method, replica=replica, panel=s['task']['panel'], task=s['task']['task'], rank=s['task'].get('rank', ''), reset=s['reset'], reset_seed=s['reset_seed'], action_space_seed=s['action_space_seed'], policy_seed=s['policy_seed'], official_success=int(success), public_success=int(public), actions=s['actions'], first_success_step=s['actions'] if success else '', C_H=s['actions'] if success else c['horizon'], baseline_calls=s['actions'], parent_calls=0, actor_calls=0, error='')
                    write_json(s['file'], row)
                    records.append(row)
                    fill(i)
                    print(json.dumps({k: row[k] for k in ('method', 'replica', 'panel', 'task', 'reset', 'official_success', 'actions')}), flush=True)
        finally:
            for env in environments:
                env.close()
        records.sort(key=lambda r: (r['panel'], r['task'], r['reset']))
        assert len(records) == len(tasks) * settings['resets']
        file = dest / 'episodes.csv.gz'
        temporary = file.with_name(file.name + '.tmp')
        with gzip.open(temporary, 'wt', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(file)
        result = dict(settings, complete=True, episodes=len(records), errors=0, successes=sum((r['official_success'] for r in records)), mean_C_H=float(np.mean([r['C_H'] for r in records])), wall_seconds=time.monotonic() - started, completed_at=time.time())
        write_json(dest / 'summary.json', result)
        return result

def environment_config(environment, environments):
    return (CFG['environments'] if environments is None else environments)[environment]

def compact_arrays(observations, actions, terminals, environment, *, environments=None):
    """Keep whole episodes before official compact terminal-state padding."""
    import numpy as np
    obs = np.asarray(observations, np.float32)
    actions = np.asarray(actions, np.float32)
    term = np.asarray(terminals, bool)
    assert len(obs) == len(actions) == len(term) and term[-1]
    assert np.isfinite(obs).all() and np.isfinite(actions).all()
    episodes = np.cumsum(np.r_[0, term[:-1]]).astype(np.int32)
    c = environment_config(environment, environments)
    if environment == 'scene':
        keep = episodes % c['fold_count'] != c['validation_fold']
        obs, actions, term = (obs[keep], actions[keep], term[keep])
        kept = np.unique(episodes[keep])
    else:
        kept = np.unique(episodes)
    assert term[-1] and int(term.sum()) == len(kept)
    term = term.astype(np.float32)
    shifted = np.r_[term[1:], np.float32(1)]
    arrays = dict(observations=obs, actions=np.clip(actions, -1 + 1e-05, 1 - 1e-05), valids=1.0 - term, terminals=np.minimum(term + shifted, 1).astype(np.float32))
    return (arrays, kept)

def raw_arrays(environment, *, environments=None):
    import numpy as np
    c = environment_config(environment, environments)
    with np.load(ROOT / c['dataset']) as data:
        arrays, episodes = compact_arrays(data['observations'], data['actions'], data['terminals'], environment, environments=environments)
    assert len(episodes) == c['training_episodes']
    assert arrays['observations'].shape[1] == c['observation_dim']
    assert arrays['actions'].shape[1] == c['action_dim']
    return arrays

def tasks_for(environment, shard, *, environments=None):
    c = environment_config(environment, environments)
    assert 0 <= shard < c['evaluation_shards']
    if environment == 'scene':
        return [dict(panel='official', task=shard + 1)]
    tasks = json.loads((ROOT / c['task_file']).read_text())
    panel = 'official' if shard == 0 else 'new_targets'
    tasks = [t for t in tasks if t['panel'] == panel]
    if shard:
        tasks = tasks[(shard - 1) * 10:shard * 10]
    assert len(tasks) == (5 if shard == 0 else 10)
    return tasks

def reset_episode(env, environment, task, reset, *, environments=None):
    import numpy as np
    c = environment_config(environment, environments)
    if environment == 'scene':
        reset_seed = c['evaluation_seed_start'] + reset
        np.random.seed(reset_seed)
        env.action_space.seed(reset_seed)
        obs, info = env.reset(seed=reset_seed, options={'task_id': task['task']})
        reference = json.loads((ROOT / c['reference_root'] / f"task_{task['task']}" / f'episode_{reset_seed}.json').read_text())
        action_seed = reset_seed
        expected_obs = np.asarray(reference['initial_observation'], np.float32)
        expected_goal = np.asarray(reference['raw_goal'], np.float32)
    else:
        with np.load(ROOT / c['reset_root'] / task['panel'] / f"task_{task['task']:03d}.npz") as d:
            reset_seed, action_seed = (int(d['reset_seeds'][reset]), int(d['action_seeds'][reset]))
            expected_obs, expected_goal = (d['observations'][reset], d['goals'][reset])
        env.action_space.seed(action_seed)
        obs, info = env.reset(seed=reset_seed, options={'task_info': {k: np.asarray(task[k], np.uint8) for k in ('init_button_states', 'goal_button_states')}})
    obs, goal = (np.asarray(obs, np.float32), np.asarray(info['goal'], np.float32))
    np.testing.assert_array_equal(obs, expected_obs)
    np.testing.assert_array_equal(goal, expected_goal)
    return (obs, goal, reset_seed, action_seed)

def check_endpoint(environment, env, task, obs, goal, success, *, environments=None):
    import numpy as np
    if environment.startswith('puzzle_'):
        from experiments.puzzle_execution import bits
        n = (environment_config(environment, environments)['observation_dim'] - 19) // 4
        public = bool(np.array_equal(bits(obs, n), bits(goal, n)))
        assert public == success
        return public
    from experiments.scene_evaluate import native_goal_for_scoring
    from experiments.scene_data import goal_hit, semantics
    native_goal = native_goal_for_scoring(env, task['task'])
    public = bool(goal_hit(semantics(obs), native_goal, 0.040001))
    assert not success or public, 'Native/public endpoint mismatch'
    return public
