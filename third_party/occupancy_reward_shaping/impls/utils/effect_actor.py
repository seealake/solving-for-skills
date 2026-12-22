from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from utils.flax_utils import TrainState
from utils.sac_networks import GCActor, MLP, default_init

@dataclass(frozen=True)
class ActorSpec:
    observation_dim: int
    effect_dim: int
    action_dim: int
    hidden_dims: tuple[int, ...] = (256, 256)
    layer_norm: bool = True
    const_std: bool = True
    learning_rate: float = 0.0003

    def validate(self) -> None:
        if self.observation_dim != 19 + 4 * self.effect_dim:
            raise ValueError('Effect observation/effect dimensions violate public schema')
        if self.effect_dim <= 0 or self.action_dim <= 0:
            raise ValueError('Effect dimensions must be positive')
        if not self.hidden_dims or any((int(x) <= 0 for x in self.hidden_dims)):
            raise ValueError('Effect hidden dimensions must be positive')
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('Effect learning rate must be finite and positive')

class EffectSelector(nn.Module):
    """Scalar logit network for one observation/effect pair."""
    hidden_dims: Sequence[int]
    layer_norm: bool = True

    @nn.compact
    def __call__(self, observations: jax.Array, effects: jax.Array) -> jax.Array:
        inputs = jnp.concatenate((observations, effects), axis=-1)
        outputs = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)(inputs)
        return nn.Dense(1, kernel_init=default_init(0.01))(outputs)[..., 0]

@dataclass
class ActorState:
    actor: TrainState
    selector_0: TrainState
    selector_1: TrainState
    rng: jax.Array
    spec: ActorSpec
    method: str

def create_extension(seed: int, spec: ActorSpec, method: str) -> ActorState:
    """Create an extension without touching the ORS factory or its RNG."""
    spec.validate()
    if method not in {'canonical', 'random', 'agnostic'}:
        raise ValueError(f'Unknown Effect method: {method}')
    root = jax.random.PRNGKey(int(seed))
    root, actor_key, selector_0_key, selector_1_key = jax.random.split(root, 4)
    example_observations = jnp.zeros((1, spec.observation_dim), dtype=jnp.float32)
    example_effects = jnp.zeros((1, spec.effect_dim), dtype=jnp.float32)
    actor_def = GCActor(hidden_dims=spec.hidden_dims, action_dim=spec.action_dim, layer_norm=spec.layer_norm, state_dependent_std=False, const_std=spec.const_std)
    actor_params = actor_def.init(actor_key, example_observations, example_effects)['params']
    actor_state = TrainState.create(actor_def, actor_params, tx=optax.adam(learning_rate=spec.learning_rate))
    selector_def = EffectSelector(spec.hidden_dims, layer_norm=spec.layer_norm)
    selector_0_params = selector_def.init(selector_0_key, example_observations, example_effects)['params']
    selector_1_params = selector_def.init(selector_1_key, example_observations, example_effects)['params']
    selector_0_state = TrainState.create(selector_def, selector_0_params, tx=optax.adam(learning_rate=spec.learning_rate))
    selector_1_state = TrainState.create(selector_def, selector_1_params, tx=optax.adam(learning_rate=spec.learning_rate))
    return ActorState(actor=actor_state, selector_0=selector_0_state, selector_1=selector_1_state, rng=root, spec=spec, method=method)

def _tree_l1_norm(tree: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(tree)
    return sum((jnp.sum(jnp.abs(x)) for x in leaves))

@jax.jit
def _update_actor(state: TrainState, observations: jax.Array, actions: jax.Array, effects: jax.Array) -> tuple[TrainState, Mapping[str, jax.Array]]:

    def loss_fn(params):
        distribution = state(observations, effects, params=params)
        loss = -jnp.mean(distribution.log_prob(actions))
        return loss
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    new_state = state.apply_gradients(grads=grads)
    return (new_state, {'loss': loss, 'grad_l1': _tree_l1_norm(grads), 'objective_mass': jnp.asarray(1.0, dtype=jnp.float32)})

def _selector_logits(state: TrainState, observations: jax.Array, all_effects: jax.Array, *, params: Any | None=None) -> jax.Array:
    batch_size = observations.shape[0]
    effect_count = all_effects.shape[0]
    repeated_observations = jnp.repeat(observations, effect_count, axis=0)
    tiled_effects = jnp.tile(all_effects, (batch_size, 1))
    logits = state(repeated_observations, tiled_effects, params=params)
    return logits.reshape((batch_size, effect_count))

@jax.jit
def _update_selector(state: TrainState, observations: jax.Array, labels: jax.Array, all_effects: jax.Array) -> tuple[TrainState, Mapping[str, jax.Array]]:

    def loss_fn(params):
        logits = _selector_logits(state, observations, all_effects, params=params)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        selected = jnp.take_along_axis(log_probs, labels[:, None], axis=1)[:, 0]
        return -jnp.mean(selected)
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    new_state = state.apply_gradients(grads=grads)
    return (new_state, {'loss': loss, 'grad_l1': _tree_l1_norm(grads), 'objective_mass': jnp.asarray(1.0, dtype=jnp.float32)})

@jax.jit
def _advance_rng(rng: jax.Array) -> jax.Array:
    return jax.random.split(rng, 2)[0]

def update_extension(extension: ActorState, observations: np.ndarray | jax.Array, actions: np.ndarray | jax.Array, effect_inputs: np.ndarray | jax.Array, labels: np.ndarray | jax.Array, all_effects: np.ndarray | jax.Array) -> tuple[ActorState, dict[str, jax.Array]]:
    """Apply one actor update and two independent selector updates."""
    obs = jnp.asarray(observations, dtype=jnp.float32)
    act = jnp.asarray(actions, dtype=jnp.float32)
    eff = jnp.asarray(effect_inputs, dtype=jnp.float32)
    target = jnp.asarray(labels, dtype=jnp.int32)
    prototypes = jnp.asarray(all_effects, dtype=jnp.float32)
    if extension.method == 'agnostic':
        eff = jnp.zeros_like(eff)
    actor, actor_info = _update_actor(extension.actor, obs, act, eff)
    if extension.method == 'agnostic':
        selector_0 = extension.selector_0
        selector_1 = extension.selector_1
        selector_info_0 = {'loss': jnp.log(jnp.asarray(extension.spec.effect_dim, dtype=jnp.float32)), 'grad_l1': jnp.asarray(0.0, dtype=jnp.float32), 'objective_mass': jnp.asarray(1.0, dtype=jnp.float32)}
        selector_info_1 = dict(selector_info_0)
    else:
        selector_0, selector_info_0 = _update_selector(extension.selector_0, obs, target, prototypes)
        selector_1, selector_info_1 = _update_selector(extension.selector_1, obs, target, prototypes)
    new_extension = ActorState(actor=actor, selector_0=selector_0, selector_1=selector_1, rng=_advance_rng(extension.rng), spec=extension.spec, method=extension.method)
    info = {'actor_loss': actor_info['loss'], 'actor_grad_l1': actor_info['grad_l1'], 'actor_objective_mass': actor_info['objective_mass'], 'selector_0_loss': selector_info_0['loss'], 'selector_0_grad_l1': selector_info_0['grad_l1'], 'selector_0_objective_mass': selector_info_0['objective_mass'], 'selector_1_loss': selector_info_1['loss'], 'selector_1_grad_l1': selector_info_1['grad_l1'], 'selector_1_objective_mass': selector_info_1['objective_mass']}
    return (new_extension, info)

@jax.jit
def _actor_mode(state: TrainState, observations: jax.Array, effects: jax.Array) -> jax.Array:
    distribution = state(observations, effects)
    raw = distribution.mode()
    return jnp.clip(raw, -1.0, 1.0)

def deterministic_actions(extension: ActorState, observations: np.ndarray | jax.Array, effects: np.ndarray | jax.Array) -> np.ndarray:
    obs = jnp.asarray(observations, dtype=jnp.float32)
    eff = jnp.asarray(effects, dtype=jnp.float32)
    if extension.method == 'agnostic':
        eff = jnp.zeros_like(eff)
    output = np.asarray(_actor_mode(extension.actor, obs, eff))
    if not np.all(np.isfinite(output)):
        raise FloatingPointError('Effect actor produced a nonfinite deterministic action')
    return output

def public_semantic_bits(observations: np.ndarray, *, effect_dim: int, sum_tolerance: float=1e-05, margin_tolerance: float=0.5) -> np.ndarray:
    """Decode the public two-slot one-hot fields and fail closed."""
    values = np.asarray(observations)
    expected_dim = 19 + 4 * int(effect_dim)
    if values.shape[-1] != expected_dim:
        raise ValueError(f'Expected public observation dimension {expected_dim}, got {values.shape[-1]}')
    indices = 19 + 4 * np.arange(effect_dim, dtype=np.int64)
    pairs = np.stack((values[..., indices], values[..., indices + 1]), axis=-1)
    if not np.all(np.isfinite(pairs)):
        raise FloatingPointError('Public semantic one-hot contains nonfinite values')
    if not np.all(np.abs(np.sum(pairs, axis=-1) - 1.0) <= sum_tolerance):
        raise ValueError('Public semantic one-hot sum check failed')
    margins = np.abs(pairs[..., 0] - pairs[..., 1])
    if not np.all(margins >= margin_tolerance):
        raise ValueError('Public semantic one-hot margin check failed')
    return np.argmax(pairs, axis=-1).astype(np.uint8)

def gf2_rank(matrix: np.ndarray) -> int:
    work = np.asarray(matrix, dtype=np.uint8).copy() & 1
    if work.ndim != 2:
        raise ValueError('GF(2) rank requires a matrix')
    rows, columns = work.shape
    rank = 0
    for column in range(columns):
        pivots = np.flatnonzero(work[rank:, column])
        if not len(pivots):
            continue
        pivot = rank + int(pivots[0])
        work[[rank, pivot]] = work[[pivot, rank]]
        for row in range(rows):
            if row != rank and work[row, column]:
                work[row] ^= work[rank]
        rank += 1
        if rank == rows:
            break
    return rank

def gf2_inverse(matrix: np.ndarray) -> np.ndarray:
    source = np.asarray(matrix, dtype=np.uint8) & 1
    if source.ndim != 2 or source.shape[0] != source.shape[1]:
        raise ValueError('GF(2) inverse requires a square matrix')
    size = source.shape[0]
    work = np.concatenate((source.copy(), np.eye(size, dtype=np.uint8)), axis=1)
    for column in range(size):
        pivots = np.flatnonzero(work[column:, column])
        if not len(pivots):
            raise ValueError('GF(2) matrix is singular')
        pivot = column + int(pivots[0])
        work[[column, pivot]] = work[[pivot, column]]
        for row in range(size):
            if row != column and work[row, column]:
                work[row] ^= work[column]
    inverse = work[:, size:] & 1
    if not np.array_equal(source @ inverse & 1, np.eye(size, dtype=np.uint8)):
        raise AssertionError('GF(2) inverse verification failed')
    return inverse

def quotient_coordinates(bits: np.ndarray, goals: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    delta = np.asarray(bits, dtype=np.uint8) ^ np.asarray(goals, dtype=np.uint8)
    return delta @ np.asarray(inverse, dtype=np.uint8).T & 1
