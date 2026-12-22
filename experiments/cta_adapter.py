"""Official CTA adapter for the independent complete-play comparison.

The caller owns data splitting, evaluation tasks and training budgets.  This
module supplies the released Scene configuration and delegates all learning,
goal sampling and action selection to the frozen upstream implementation.
Sampler RNG state is separate from the agent RNG and must also be checkpointed.
"""
from __future__ import annotations
import contextvars
import copy
from functools import lru_cache
from typing import Mapping
import numpy as np
_SAMPLING_RNG = contextvars.ContextVar('cta_sampling_rng', default=None)

class _NumpyWithLocalRandom:
    """Preserve upstream NumPy operations without changing process-global RNG."""

    def __getattr__(self, name):
        if name == 'random':
            current = _SAMPLING_RNG.get()
            return np.random if current is None else current
        return getattr(np, name)

@lru_cache(maxsize=1)
def _modules():
    from third_party.cta.impls.agents import cta
    from third_party.cta.impls.utils import datasets
    datasets.np = _NumpyWithLocalRandom()
    return (cta, datasets)

def configuration() -> dict:
    """Released scene-play-v0 settings, without reduced-size test networks."""
    cta, _ = _modules()
    cfg = cta.get_config().to_dict()
    cfg.update(subgoal_steps=10, tr_latent_dim=8, batch_size=256, encoder=None, frame_stack=None)
    return cfg

def _config(cfg: Mapping | None) -> dict:
    value = copy.deepcopy(dict(configuration() if cfg is None else cfg))
    for name in value:
        if name.endswith('_hidden_dims'):
            value[name] = tuple(value[name])
    return value

def create(seed: int, example_batch: Mapping, cfg: Mapping | None=None):
    """Create the released agent; its update and Flax state are unchanged."""
    cta, _ = _modules()
    return cta.CTAAgent.create(int(seed), example_batch['observations'], example_batch['actions'], _config(cfg))

class Sampler:
    """Checkpointable isolated RNG around the unchanged official HGCDataset."""

    def __init__(self, arrays: Mapping, cfg: Mapping, seed: int):
        _, datasets = _modules()
        missing = {'observations', 'actions', 'terminals'} - set(arrays)
        if missing:
            raise ValueError(f'CTA dataset missing fields: {sorted(missing)}')
        n = len(arrays['observations'])
        if not n or any((len(value) != n for value in arrays.values())):
            raise ValueError('CTA dataset arrays must have equal nonzero lengths')
        terminal = np.asarray(arrays['terminals'])
        if terminal.shape != (n,) or not terminal[-1]:
            raise ValueError('CTA dataset must end at a complete trajectory')
        if 'next_observations' not in arrays and 'valids' not in arrays:
            raise ValueError('Compact CTA dataset requires valid transition mask')
        if 'valids' in arrays and (not np.any(np.asarray(arrays['valids']) > 0)):
            raise ValueError('CTA dataset contains no valid transitions')
        self.config = _config(cfg)
        self.rng = np.random.RandomState(int(seed))
        self.dataset = datasets.HGCDataset(datasets.Dataset.create(**arrays), self.config)
        self.size = self.dataset.size

    def sample(self, batch_size: int | None=None, idxs=None, evaluation=False):
        count = self.config['batch_size'] if batch_size is None else int(batch_size)
        if count <= 0:
            raise ValueError('CTA batch size must be positive')
        token = _SAMPLING_RNG.set(self.rng)
        try:
            return self.dataset.sample(count, idxs=idxs, evaluation=evaluation)
        finally:
            _SAMPLING_RNG.reset(token)

    def get_state(self):
        return copy.deepcopy(self.rng.get_state())

    def set_state(self, state):
        self.rng.set_state(copy.deepcopy(state))

def make_sampler(arrays: Mapping, cfg: Mapping, seed: int) -> Sampler:
    """Use the caller's already split complete trajectories; no file I/O."""
    return Sampler(arrays, cfg, seed)

@lru_cache(maxsize=1)
def _batched_action():
    import jax

    def one(model, observation, goal, key):
        return model.sample_actions(observation, goal, seed=key, temperature=0.0)
    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0)))

def action(model, observations, goals, keys):
    """Official temperature-zero actions, scalar or one key per vector row.

    A single key also supports the upstream native batch call.  Per-row keys
    are vmapped, preserving the scalar policy used by independent episodes.
    """
    import jax
    if jax.random.key_data(keys).ndim == 1:
        return model.sample_actions(observations, goals, seed=keys, temperature=0.0)
    return _batched_action()(model, observations, goals, keys)
