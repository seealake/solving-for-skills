"""Fresh local BC, effect-aware discrete IQL, and pinned official SHARSA.

No parent, occupancy model, old actor, residual solver or useful mask is imported.
SHARSA changes its real-data sampler, not its network/loss/inference implementation.
"""
import copy
from typing import Any
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from third_party.horizon_reduction.utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from third_party.horizon_reduction.utils.networks import GCValue, MLP, default_init
from third_party.horizon_reduction.agents.gciql import GCIQLAgent
from third_party.horizon_reduction.agents.sharsa import SHARSAAgent, get_config as sharsa_config
from third_party.occupancy_reward_shaping.impls.utils.sac_networks import GCActor as LocalGCActor

@jax.jit
def sharsa_batch(model, observations, goals, keys):
    """Batch transport with scalar-shaped upstream computations and independent keys."""
    return jax.lax.map(lambda x: model.sample_actions(x[0], x[1], seed=x[2]), (observations, goals, keys))
CONFIGS = {'actor': dict(batch_size=256, updates=20000, hidden_dims=(256, 256), lr=0.0003, layer_norm=True, const_std=True, horizon=48), 'iql': dict(batch_size=1024, updates=1000000, actor_hidden_dims=(1024,) * 4, value_hidden_dims=(1024,) * 4, effect_embedding_dims=(256, 1024), lr=0.0003, layer_norm=True, discount=0.999, expectile=0.9, alpha=1.0, tau=0.005, actor_loss='categorical_awr', weight_cap=100.0, macro_sampling='uniform-effect/uniform-event', macro_start='window_start', reward='negative discounted primitive action cost until first semantic hit', bootstrap='gamma**actual_duration; no bootstrap after goal hit'), 'sharsa': dict(sharsa_config().to_dict(), updates=1000000)}
CONFIGS['sharsa'].update(action_dim=5, goal_dim=24)

class LocalBC(flax.struct.PyTreeNode):
    network: Any

    @jax.jit
    def update(self, batch):

        def loss(params):
            dist = self.network(batch['observations'], batch['effects'], params=params)
            loss = -dist.log_prob(batch['actions']).mean()
            return (loss, dict(actor_loss=loss, mse=jnp.square(dist.mode() - batch['actions']).mean()))
        network, info = self.network.apply_loss_fn(loss)
        return (self.replace(network=network), info)

    @jax.jit
    def actions(self, observations, effects):
        return jnp.clip(self.network(observations, effects).mode(), -1, 1)

class EffectPolicy(nn.Module):
    """Scores explicitly supplied candidate effects; no residual features."""

    @nn.compact
    def __call__(self, observations, goals, effects):
        features = MLP((1024,) * 4, activate_final=True, layer_norm=True)(jnp.concatenate([observations, goals], -1))
        candidates = MLP((256, 1024), activate_final=True, layer_norm=True)(effects)
        return jnp.einsum('...d,kd->...k', features, candidates) / jnp.sqrt(1024.0)

class SkillIQL(GCIQLAgent):
    effects: Any = None

    def critic_loss(self, batch, grad_params):
        nv = self.network.select('value')(batch['next_observations'], batch['value_goals'])
        target = batch['rewards'] + batch['discounts'] * batch['masks'] * nv
        q1, q2 = self.network.select('critic')(batch['observations'], batch['value_goals'], batch['effects'], params=grad_params)
        loss = (jnp.square(q1 - target) + jnp.square(q2 - target)).mean()
        return (loss, dict(critic_loss=loss, q_mean=target.mean(), q_max=target.max(), q_min=target.min()))

    def value_loss(self, batch, grad_params):
        q1, q2 = self.network.select('target_critic')(batch['observations'], batch['value_goals'], batch['effects'])
        q = jnp.minimum(q1, q2)
        v = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        loss = self.expectile_loss(q - v, q - v, self.config['expectile']).mean()
        return (loss, dict(value_loss=loss, v_mean=v.mean(), v_min=v.min(), v_max=v.max()))

    def actor_loss(self, batch, grad_params, rng=None):
        v = self.network.select('value')(batch['observations'], batch['actor_goals'])
        q1, q2 = self.network.select('critic')(batch['observations'], batch['actor_goals'], batch['effects'])
        adv = jnp.minimum(q1, q2) - v
        weights = jnp.exp(jnp.minimum(adv * self.config['alpha'], jnp.log(100.0)))
        logits = self.network.select('actor')(batch['observations'], batch['actor_goals'], self.effects, params=grad_params)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), batch['labels'][..., None], -1).squeeze(-1)
        loss = -(weights * logp).mean()
        return (loss, dict(actor_loss=loss, adv=adv.mean(), bc_log_prob=logp.mean(), weight_mean=weights.mean(), label_accuracy=(jnp.argmax(logits, -1) == batch['labels']).mean()))

    @jax.jit
    def scores(self, observations, goals):
        return self.network.select('actor')(observations, goals, self.effects)

def create(kind, seed, prototypes):
    cfg = copy.deepcopy(CONFIGS[kind])
    key = jax.random.PRNGKey(seed)
    obs = jnp.zeros((1, 115), jnp.float32)
    goals = jnp.zeros((1, 24), jnp.float32)
    acts = jnp.zeros((1, 5), jnp.float32)
    if kind == 'sharsa':
        return SHARSAAgent.create(seed, dict(observations=obs, actions=acts, high_actor_goals=goals), cfg)
    if kind == 'actor':
        model = LocalGCActor(hidden_dims=(256, 256), action_dim=5, layer_norm=True, const_std=True)
        params = model.init(key, obs, goals)['params']
        return LocalBC(TrainState.create(model, params, tx=optax.adam(cfg['lr'])))
    assert kind == 'iql'
    key, init_key = jax.random.split(key)
    value = GCValue(hidden_dims=(1024,) * 4, layer_norm=True, num_ensembles=1)
    critic = GCValue(hidden_dims=(1024,) * 4, layer_norm=True, num_ensembles=2)
    modules = ModuleDict(dict(value=value, critic=critic, target_critic=copy.deepcopy(critic), actor=EffectPolicy()))
    effects = jnp.asarray(prototypes, jnp.float32)
    params = modules.init(init_key, value=(obs, goals), critic=(obs, goals, goals), target_critic=(obs, goals, goals), actor=(obs, goals, effects))['params']
    params['modules_target_critic'] = params['modules_critic']
    network = TrainState.create(modules, params, tx=optax.adam(cfg['lr']))
    return SkillIQL(rng=key, network=network, config=flax.core.FrozenDict(cfg), effects=effects)
