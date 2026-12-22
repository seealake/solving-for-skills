"""Official DQC adapter with unchanged goal relabeling and flow extraction.

The common runner supplies complete compact play arrays and the public decoded
Puzzle goal bits in ``oracle_reps``. Evaluation returns the entire policy chunk;
the runner executes it in order and replans when it is consumed, as upstream.
"""
from __future__ import annotations
import contextvars
import copy
from functools import lru_cache
from typing import Mapping
import numpy as np
_SAMPLING_RNG = contextvars.ContextVar('dqc_sampling_rng', default=None)

class _NumpyWithLocalRandom:

    def __getattr__(self, name):
        if name == 'random':
            current = _SAMPLING_RNG.get()
            return np.random if current is None else current
        return getattr(np, name)

@lru_cache(maxsize=1)
def _modules():
    from third_party.dqc.agents import dqc
    from third_party.dqc.utils import datasets
    datasets.np = _NumpyWithLocalRandom()
    return (dqc, datasets)

def configuration(environment: str) -> dict:
    """Freeze published settings for the approved two Puzzle comparisons."""
    overrides = {'puzzle_4x5': dict(policy_chunk_size=5, kappa_b=0.9), 'puzzle_4x6': dict(policy_chunk_size=1, kappa_b=0.7)}
    if environment not in overrides:
        raise ValueError(f'DQC comparison does not include {environment!r}')
    dqc, _ = _modules()
    cfg = dqc.get_config().to_dict()
    cfg.update(overrides[environment])
    return cfg

def _config(cfg: Mapping) -> dict:
    value = copy.deepcopy(dict(cfg))
    for name in value:
        if name.endswith('_hidden_dims') or (name == 'ob_dims' and value[name] is not None):
            value[name] = tuple(value[name])
    return value

def create(seed: int, example_batch: Mapping, cfg: Mapping):
    """Delegate initialization to upstream, including dimensions from data."""
    dqc, _ = _modules()
    return dqc.DQCAgent.create(int(seed), example_batch, _config(cfg))

class Sampler:
    """Exact CGCDataset draws with a separately checkpointed NumPy RNG."""

    def __init__(self, arrays: Mapping, cfg: Mapping, seed: int):
        _, datasets = _modules()
        missing = {'observations', 'actions', 'terminals', 'valids', 'oracle_reps'} - set(arrays)
        if missing:
            raise ValueError(f'DQC compact dataset missing fields: {sorted(missing)}')
        n = len(arrays['observations'])
        if not n or any((len(value) != n for value in arrays.values())):
            raise ValueError('DQC dataset arrays must have equal nonzero lengths')
        terminal = np.asarray(arrays['terminals'])
        if terminal.shape != (n,) or not terminal[-1]:
            raise ValueError('DQC dataset must end at a complete trajectory')
        self.config = _config(cfg)
        self.rng = np.random.RandomState(int(seed))
        self.dataset = datasets.CGCDataset(datasets.Dataset.create(**arrays), self.config)
        self.size = self.dataset.size
        if not len(self.dataset.dataset.valid_idxs):
            raise ValueError('DQC dataset contains no complete critic-horizon chunks')

    def sample(self, batch_size: int | None=None, idxs=None, evaluation=False):
        count = self.config['batch_size'] if batch_size is None else int(batch_size)
        if count <= 0:
            raise ValueError('DQC batch size must be positive')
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
    return Sampler(arrays, cfg, seed)

@lru_cache(maxsize=1)
def _batched_action():
    import jax

    def one(model, observation, goal, key):
        return model.sample_actions(observation, goal, seed=key)
    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0)))

def action(model, observations, goals, keys):
    """Return full action chunks with independent candidate RNG for each row.

    Goal inputs are decoded public bits. Unlike CTA, the DQC policy draws its
    candidates even at evaluation: no temperature or candidate-count override.
    """
    import jax
    if jax.random.key_data(keys).ndim == 1:
        return model.sample_actions(observations, goals, seed=keys)
    return _batched_action()(model, observations, goals, keys)
