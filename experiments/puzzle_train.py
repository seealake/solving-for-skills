"""Train the local Puzzle actor using the paper's fixed windows and seeds."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import flax
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sample_indices(rng, offsets, transitions, starts, effect_dim, batch_size):
    effects = rng.integers(0, effect_dim, size=batch_size)
    counts = offsets[effects + 1] - offsets[effects]
    assert np.all(counts > 0)
    events = offsets[effects] + np.floor(rng.random(batch_size) * counts).astype(np.int64)
    lengths = transitions[events] - starts[events] + 1
    rows = starts[events] + np.floor(rng.random(batch_size) * lengths).astype(np.int64)
    return effects, events, rows


def write_json(path, value):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        staged.replace(path)


def train(environment, replica, method='canonical'):
    cfg = json.loads(Path(__file__).with_name('puzzle_actor_config.json').read_text())
    seed = cfg['actor_seeds'][replica]
    sampling_seed = cfg['sampler_seeds'][environment][str(seed)]
    folder = ROOT / 'results/puzzle_actors' / environment / method / f'seed_{seed}'
    file = folder / f"actor_step_{cfg['steps']}.pkl"
    summary_path = folder / 'training_summary.json'
    identity = dict(environment=environment, method=method, actor_seed=seed, sampler_seed=sampling_seed,
                    steps=cfg['steps'], batch_size=cfg['batch_size'],
                    actor_only_checkpoint=dict(path=file.relative_to(ROOT).as_posix()))
    folder.mkdir(parents=True, exist_ok=True)
    summary = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if not summary.get('complete') or any(summary.get(k) != v for k, v in identity.items()):
            raise ValueError(f'Actor training configuration mismatch: {folder}')
        if not file.is_file():
            raise FileNotFoundError(f'Completed actor is missing its checkpoint: {file}')

    # The checkpoint is published first. Its identity lets a retry finish the
    # summary without training again after an interruption between the writes.
    payload = None
    if file.is_file():
        try:
            with file.open('rb') as f:
                payload = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            if summary is not None:
                raise
        if payload is not None:
            if (payload['method'], payload['extension_seed'], payload['update_count']) != (method, seed, cfg['steps']):
                raise ValueError(f'Actor checkpoint mismatch: {file}')
            if payload.get('training_identity', identity) != identity:
                raise ValueError(f'Actor training configuration mismatch: {file}')
    if payload is None:
        payload = fit(environment, method, cfg, seed, sampling_seed)
        payload['training_identity'] = identity
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / file.name
            with staged.open('wb') as f:
                pickle.dump(payload, f, protocol=5)
            staged.replace(file)
    if summary is None:
        summary = dict(identity, complete=True, guard_artifact_opened=False,
                       validation_npz_access_count=0, policy_outcome_access_count=0)
        write_json(summary_path, summary)
    if environment == 'puzzle_4x6' and method == 'canonical':
        shared = ROOT / 'results/composition/training/actor_shared' / f'replica_{replica}'
        shared.mkdir(parents=True, exist_ok=True)
        write_json(shared / 'summary.json', dict(complete=True, reused_local_actor=True,
                   checkpoint=file.relative_to(ROOT).as_posix(), seed=seed, updates=cfg['steps']))
    return summary


def fit(environment, method, cfg, seed, sampling_seed):
    source = ROOT / 'results/puzzle_data' / environment
    description = json.loads((source / 'data_description.json').read_text())
    with np.load(source / 'effect_dictionary.npz') as z:
        prototypes = z['prototypes'].astype(np.float32)
    with np.load(source / 'fit_events.npz') as z:
        transitions, starts, labels, random_labels, offsets = (
            z[k] for k in ('transition_index', 'window_start', 'true_label', 'random_label', 'effect_offsets'))
    with np.load(description['dataset_path']) as z:
        observations, actions = z['observations'], z['actions']
    return fit_windows(observations, actions, prototypes, transitions, starts,
                       random_labels if method == 'random' else labels, offsets,
                       method, cfg, seed, sampling_seed)


def fit_windows(observations, actions, prototypes, transitions, starts, labels, offsets,
                method, cfg, seed, sampling_seed):
    sys.path.insert(0, str(ROOT / 'third_party/occupancy_reward_shaping/impls'))
    from utils.effect_actor import ActorSpec, create_extension, update_extension

    spec = ActorSpec(observation_dim=observations.shape[-1], effect_dim=len(prototypes),
                     action_dim=actions.shape[-1], hidden_dims=tuple(cfg['hidden_dims']),
                     layer_norm=cfg['layer_norm'], const_std=cfg['const_std'],
                     learning_rate=cfg['learning_rate'])
    state = create_extension(seed, spec, method)
    rng = np.random.default_rng(sampling_seed)
    for step in range(1, cfg['steps'] + 1):
        _, event, rows = sample_indices(rng, offsets, transitions, starts, spec.effect_dim, cfg['batch_size'])
        selected = labels[event]
        state, info = update_extension(state, observations[rows], actions[rows], prototypes[selected], selected, prototypes)
        if step == 1 or step % cfg['log_interval'] == 0 or step == cfg['steps']:
            metrics = {k:float(v) for k,v in jax.device_get(info).items()}
            assert all(np.isfinite(v) for v in metrics.values())
            print(json.dumps(dict(step=step, **metrics)), flush=True)
    return dict(spec=asdict(spec), method=method, extension_seed=seed, update_count=cfg['steps'],
                actor=flax.serialization.to_state_dict(jax.device_get(state.actor)),
                selector_parameters_present=False, risk_parameters_present=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--environment', choices=['puzzle_4x5','puzzle_4x6'], required=True)
    p.add_argument('--replica', type=int, choices=range(8), required=True)
    p.add_argument('--method', choices=['canonical','random','agnostic'], default='canonical')
    args = p.parse_args()
    train(args.environment, args.replica, args.method)
