"""Train the Scene actor, Skill-IQL selector and LAVL baseline."""
import argparse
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
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
from flax.training.train_state import TrainState
import optax
from experiments.scene_config import CFG, path, fold_is_validation, replicas
from experiments.scene_data import OUT, MASK, SCALE, NAMES, seed, MacroData, lavl_arrays, save_json, training_directory
from experiments.scene_models import create, CONFIGS

class PhaseActor(nn.Module):
    hidden_dims: tuple
    action_dim: int

    @nn.compact
    def __call__(self, x):
        for width in self.hidden_dims:
            x = nn.LayerNorm()(nn.gelu(nn.Dense(width)(x)))
        return nn.Dense(self.action_dim)(x)

def actor_features(obs, sem, k, target, phase, mean, std, xp=np):
    mask = xp.asarray(MASK)[k]
    scale = xp.asarray(SCALE)
    return xp.concatenate([(obs - mean) / std, xp.eye(len(NAMES))[k], target * mask * scale, (target - sem) * mask * scale, xp.eye(len(CFG['execution']['phase_names']))[phase]], axis=-1)

def actor_create(initialization_seed):
    cfg = CONFIGS['actor']
    dimensions = json.loads((OUT / 'data/summary.json').read_text())
    nin = dimensions['observation_dim'] + len(NAMES) + 2 * dimensions['semantic_dim'] + len(CFG['execution']['phase_names'])
    module = PhaseActor(tuple(cfg['hidden_dims']), dimensions['action_dim'])
    params = module.init(jax.random.PRNGKey(initialization_seed), jnp.zeros((1, nin)))['params']
    state = TrainState.create(apply_fn=module.apply, params=params, tx=optax.adam(cfg['lr']))
    return (state, module)

def save_checkpoint(file, value):
    temp = Path(str(file) + '.tmp')
    with gzip.open(temp, 'wb', compresslevel=3) as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(file)

def reserve_development(kind, updates):
    dest = OUT / 'development'
    dest.mkdir(exist_ok=True)
    with (dest / 'training_allocations.jsonl').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        previous = [json.loads(line) for line in stream if line.strip()]
        assert sum((x['updates'] for x in previous)) + updates <= CFG['development']['update_limit']
        stream.write(json.dumps(dict(kind=kind, updates=updates, time=time.time())) + '\n')
        stream.flush()

def validation_metrics(kind, model, validation_seed):
    """Fixed offline diagnostics, without model selection or gradient updates."""
    size = CFG['preflight']['batch_size']
    if kind == 'actor':
        rng = np.random.default_rng(validation_seed)
        with np.load(path('public_data')) as z:
            obs = z['observations']
            actions = z['actions']
            sem = z['semantics']
            mean = z['mean']
            std = z['std']
        with np.load(path('phase_segments')) as z:
            rows = z['segments']
        rows = rows[fold_is_validation(rows[:, 5])]
        metrics = {}
        for subtype, phase in sorted(set(zip(rows[:, 6], rows[:, 3]))):
            group = rows[(rows[:, 6] == subtype) & (rows[:, 3] == phase)]
            selected = group[rng.integers(len(group), size=size)]
            ix = selected[:, 0] + (rng.random(size) * (selected[:, 1] - selected[:, 0])).astype(int)
            x = actor_features(obs[ix], sem[ix], selected[:, 2], sem[selected[:, 4]], selected[:, 3], mean, std)
            prediction = np.asarray(model.apply_fn({'params': model.params}, jnp.asarray(x)))
            metrics[f'mse_subtype_{subtype}_phase_{phase}'] = float(np.mean((prediction - actions[ix]) ** 2))
    else:
        if kind == 'iql':
            sampler = MacroData(validation_seed, validation=True)
            batch = sampler.sample(size)
        else:
            from third_party.lavl.utils.datasets import Dataset, HGCDataset
            saved = np.random.get_state()
            np.random.seed(validation_seed)
            sampler = HGCDataset(Dataset.create(**lavl_arrays(validation=True)), CONFIGS[kind])
            batch = sampler.sample(size)
            np.random.set_state(saved)

        @jax.jit
        def losses(agent, batch):
            return agent.total_loss(batch, agent.network.params)
        loss, info = losses(model, batch)
        metrics = {k: float(v) for k, v in jax.device_get(info).items()}
        metrics['total_loss'] = float(loss)
        if kind == 'iql':
            covered = batch['positive_mask'][:, 1:].any(-1)
            metrics['observed_request_covered_by_shared_catalog'] = float(covered.mean())
    assert all((np.isfinite(v) for v in metrics.values()))
    return dict(episodes='validation fold only', samples_per_group=size, metrics=metrics, selects_checkpoint=False)

def train(kind, replica, development=False, updates=None):
    assert 0 <= replica < replicas()
    cfg = CONFIGS[kind]
    total = int(updates if development and updates is not None else cfg['updates'])
    dest = training_directory(kind, replica, development)
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    summary = dest / 'summary.json'
    checkpoint = dest / 'checkpoint.pkl.gz'
    if summary.exists():
        s = json.loads(summary.read_text())
        assert s['complete'] and s['updates'] == total
        return s
    initialization_seed = seed(kind, replica, 'initialization', development)
    sampling_seed = seed(kind, replica, 'sampling', development)
    validation_seed = seed(kind, replica, 'validation', development)
    assert len({initialization_seed, sampling_seed, validation_seed}) == 3
    if development and (not checkpoint.exists()):
        reserve_development(kind, total)
    if kind == 'actor':
        model, module = actor_create(initialization_seed)
        with np.load(path('public_data')) as z:
            obs = z['observations']
            act = z['actions']
            sem = z['semantics']
            mean = z['mean']
            std = z['std']
        with np.load(path('phase_segments')) as z:
            segments = z['segments']
        trainrows = segments[~fold_is_validation(segments[:, 5])]
        phase_keys = sorted(set(zip(trainrows[:, 6], trainrows[:, 3])))
        groups = [trainrows[(trainrows[:, 6] == st) & (trainrows[:, 3] == phase)] for st, phase in phase_keys]
        assert min(map(len, groups)) >= CFG['data']['minimum_actor_windows_per_group']
        bank = np.zeros((len(groups), max(map(len, groups)), segments.shape[1]), np.int32)
        for group, rows in enumerate(groups):
            bank[group, :len(rows)] = rows
        obs, act, sem, mean, std, banks, lengths = map(jnp.asarray, (obs, act, sem, mean, std, bank, list(map(len, groups))))
        sampler_key = jax.random.PRNGKey(sampling_seed)

        def one_update(carry, _):
            state, key = carry
            key, a, b, c = jax.random.split(key, 4)
            bucket = jax.random.randint(a, (cfg['batch_size'],), 0, len(groups))
            ix = (jax.random.uniform(b, (cfg['batch_size'],)) * lengths[bucket]).astype(jnp.int32)
            rows = banks[bucket, ix]
            ix = rows[:, 0] + (jax.random.uniform(c, (cfg['batch_size'],)) * (rows[:, 1] - rows[:, 0])).astype(jnp.int32)
            features = actor_features(obs[ix], sem[ix], rows[:, 2], sem[rows[:, 4]], rows[:, 3], mean, std, jnp)

            def loss(params):
                return 0.5 * jnp.square(module.apply({'params': params}, features) - act[ix]).sum(-1).mean()
            loss, grad = jax.value_and_grad(loss)(state.params)
            return ((state.apply_gradients(grads=grad), key), loss)

        @jax.jit
        def actor_block(state, key):
            (state, key), loss = jax.lax.scan(one_update, (state, key), None, length=cfg['block_updates'])
            return (state, key, dict(actor_loss=loss.mean()))
        sampler = None
    else:
        model = create(kind, initialization_seed)
        sampler_key = None
        if kind == 'iql':
            sampler = MacroData(sampling_seed)
        else:
            from third_party.lavl.utils.datasets import Dataset, HGCDataset
            np.random.seed(sampling_seed)
            sampler = HGCDataset(Dataset.create(**lavl_arrays()), cfg)

        @jax.jit
        def agent_block(agent, batches):
            agent, metrics = jax.lax.scan(lambda a, b: a.update(b), agent, batches)
            return (agent, jax.tree_util.tree_map(lambda x: x.mean(0), metrics))
    step = 0
    prior = 0.0
    attempt = 1
    if checkpoint.exists():
        with gzip.open(checkpoint, 'rb') as stream:
            saved = pickle.load(stream)
        state = saved['state']
        if kind == 'actor':
            if state['opt_state'] is None:
                state['opt_state'] = flax.serialization.to_state_dict(model.opt_state)
        elif state['network']['opt_state'] is None:
            state['network']['opt_state'] = flax.serialization.to_state_dict(model.network.opt_state)
        model = flax.serialization.from_state_dict(model, state)
        step = saved['updates']
        prior = saved['wall_seconds']
        attempt = saved['attempt'] + 1
        if kind == 'actor':
            sampler_key = jnp.asarray(saved['sampler_state'])
        elif kind == 'iql':
            sampler.rng.bit_generator.state = saved['sampler_state']
        else:
            np.random.set_state(saved['sampler_state'])
    record = dict(kind=kind, replica=replica, root_seed=CFG['seeds']['models'][kind][replica], initialization_seed=initialization_seed, sampling_seed=sampling_seed, validation_seed=validation_seed, config=cfg, development=development, total_updates=total, backend=jax.default_backend(), cpu_affinity=sorted(os.sched_getaffinity(0)), old_weights_loaded=False, completed_from_fresh_initialization=True, resume_step=step)
    save_json(dest / 'config.json', record)
    began = time.monotonic()
    first_step = step
    last_log_time = began
    last_log_step = step
    assert total % cfg['block_updates'] == 0
    with (dest / 'train.jsonl').open('a') as stream:
        while step < total:
            if kind == 'actor':
                model, sampler_key, info = actor_block(model, sampler_key)
            else:
                batches = [sampler.sample(cfg['batch_size']) for _ in range(cfg['block_updates'])]
                batches = {k: np.stack([b[k] for b in batches]) for k in batches[0]}
                model, info = agent_block(model, batches)
            step += cfg['block_updates']
            if step % cfg['log_interval'] == 0 or step == total:
                values = {k: float(v) for k, v in jax.device_get(info).items()}
                assert all((np.isfinite(x) for x in values.values())), values
                now = time.monotonic()
                seconds = prior + now - began
                row = dict(updates=step, attempt=attempt, wall_seconds=seconds, updates_per_second=(step - first_step) / max(now - began, 1e-06), interval_updates_per_second=(step - last_log_step) / max(now - last_log_time, 1e-06), interval_includes_compilation=last_log_step == first_step, **values)
                last_log_time = now
                last_log_step = step
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                save_json(dest / 'status.json', dict(record, complete=False, updated_at=time.time(), **row))
                print(json.dumps(row), flush=True)
            if step % cfg['checkpoint_interval'] == 0 or step == total:
                state = flax.serialization.to_state_dict(jax.device_get(model))
                if step == total:
                    if kind == 'actor':
                        state['opt_state'] = None
                    else:
                        state['network']['opt_state'] = None
                sampler_state = np.asarray(sampler_key) if kind == 'actor' else sampler.rng.bit_generator.state if kind == 'iql' else np.random.get_state()
                save_checkpoint(checkpoint, dict(record, updates=step, attempt=attempt, state=state, wall_seconds=prior + time.monotonic() - began, sampler_state=sampler_state))
    heldout = validation_metrics(kind, model, validation_seed)
    result = dict(record, complete=True, updates=step, attempts=attempt, checkpoint=str(checkpoint), heldout=heldout, checkpoint_bytes=checkpoint.stat().st_size, wall_seconds=prior + time.monotonic() - began, completed_at=time.time())
    save_json(summary, result)
    save_json(dest / 'status.json', result)
    print('TRAIN_COMPLETE', json.dumps(result), flush=True)
    return result

def load_model(kind, replica, development=False):
    dest = training_directory(kind, replica, development)
    info = json.loads((dest / 'summary.json').read_text())
    checkpoint = dest / 'checkpoint.pkl.gz'
    assert info['complete']
    with gzip.open(checkpoint, 'rb') as stream:
        saved = pickle.load(stream)
    if kind == 'actor':
        state, module = actor_create(info['initialization_seed'])
        params = flax.serialization.from_state_dict(state.params, saved['state']['params'])

        @jax.jit
        def predict(features):
            return jnp.clip(module.apply({'params': params}, features), -1, 1)
        return (predict, info)
    model = create(kind, info['initialization_seed'])
    params = flax.serialization.from_state_dict(model.network.params, saved['state']['network']['params'])
    return (model.replace(network=model.network.replace(params=jax.device_put(params), opt_state=None)), info)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=list(CONFIGS), required=True)
    parser.add_argument('--replica', type=int, required=True)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args()
    train(args.kind, args.replica, args.development, args.updates)
