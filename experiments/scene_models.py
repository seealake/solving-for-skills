"""Frozen-actor candidate IQL and the official Scene LAVL model."""
import copy
import json
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from third_party.horizon_reduction.utils.flax_utils import ModuleDict, TrainState
from third_party.horizon_reduction.utils.networks import GCValue, MLP
from third_party.horizon_reduction.agents.gciql import GCIQLAgent
from third_party.lavl.agents.lavl import LAVLAgent, get_config as lavl_config
from experiments.scene_config import CFG, path
CONFIGS = copy.deepcopy(CFG['training'])
CONFIGS['lavl'] = dict(lavl_config().to_dict(), **CONFIGS['lavl'])

class RequestPolicy(nn.Module):
    hidden_dims: tuple
    candidate_dims: tuple

    @nn.compact
    def __call__(self, observations, goals, candidates):
        context = MLP(self.hidden_dims, activate_final=True, layer_norm=True)(jnp.concatenate([observations, goals], -1))
        requests = MLP(self.candidate_dims, activate_final=True, layer_norm=True)(candidates)
        return jnp.einsum('...d,...kd->...k', context, requests) / jnp.sqrt(float(self.hidden_dims[-1]))

class CandidateIQL(GCIQLAgent):

    def critic_loss(self, batch, grad_params):
        nv = self.network.select('value')(batch['next_observations'], batch['value_goals'])
        target = batch['rewards'] + batch['discounts'] * batch['masks'] * nv
        q1, q2 = self.network.select('critic')(batch['observations'], batch['value_goals'], batch['requests'], params=grad_params)
        return (((q1 - target) ** 2 + (q2 - target) ** 2).mean(), dict(critic_target=target.mean(), q_mean=((q1 + q2) / 2).mean()))

    def value_loss(self, batch, grad_params):
        q1, q2 = self.network.select('target_critic')(batch['observations'], batch['value_goals'], batch['requests'])
        q = jnp.minimum(q1, q2)
        v = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        return (self.expectile_loss(q - v, q - v, self.config['expectile']).mean(), dict(v_mean=v.mean()))

    def actor_loss(self, batch, grad_params, rng=None):
        v = self.network.select('value')(batch['observations'], batch['actor_goals'])
        q1, q2 = self.network.select('critic')(batch['observations'], batch['actor_goals'], batch['requests'])
        adv = jnp.minimum(q1, q2) - v
        weights = jnp.exp(jnp.minimum(adv * self.config['alpha'], jnp.log(self.config['weight_cap'])))
        logits = self.network.select('actor')(batch['observations'], batch['actor_goals'], batch['candidates'], params=grad_params)
        lognormal = jax.scipy.special.logsumexp(jnp.where(batch['candidate_mask'], logits, -jnp.inf), axis=-1)
        logpositive = jax.scipy.special.logsumexp(jnp.where(batch['positive_mask'], logits, -jnp.inf), axis=-1)
        active = batch['actor_active'].astype(jnp.float32)
        loss = -(active * weights * (logpositive - lognormal)).sum() / jnp.maximum(active.sum(), 1.0)
        choice = jnp.argmax(jnp.where(batch['candidate_mask'], logits, -jnp.inf), axis=-1)
        accuracy = jnp.take_along_axis(batch['positive_mask'], choice[..., None], axis=-1).squeeze(-1)
        return (loss, dict(adv_mean=adv.mean(), weight_mean=weights.mean(), bc_log_probability=(logpositive - lognormal).mean(), actor_active=active.mean(), candidate_accuracy=(active * accuracy).sum() / jnp.maximum(active.sum(), 1.0)))

    @jax.jit
    def scores(self, observations, goals, candidates):
        return self.network.select('actor')(observations, goals, candidates)

def create(kind, model_seed):
    cfg = copy.deepcopy(CONFIGS[kind])
    dimensions = json.loads((path('output') / 'data/summary.json').read_text())
    if kind == 'lavl':
        return LAVLAgent.create(model_seed, jnp.zeros((1, dimensions['observation_dim'])), jnp.zeros((1, dimensions['action_dim'])), cfg)
    assert kind == 'iql'
    key, init_key = jax.random.split(jax.random.PRNGKey(model_seed))
    obs = jnp.zeros((1, dimensions['high_observation_dim']))
    goals = jnp.zeros((1, dimensions['semantic_dim']))
    requests = jnp.zeros((1, dimensions['request_feature_dim']))
    candidates = requests[:, None, :]
    hidden = tuple(cfg['hidden_dims'])
    embedding = tuple(cfg['candidate_embedding_dims'])
    assert hidden[-1] == embedding[-1]
    value = GCValue(hidden_dims=hidden, layer_norm=True, num_ensembles=1)
    critic = GCValue(hidden_dims=hidden, layer_norm=True, num_ensembles=2)
    modules = ModuleDict(dict(value=value, critic=critic, target_critic=copy.deepcopy(critic), actor=RequestPolicy(hidden, embedding)))
    params = modules.init(init_key, value=(obs, goals), critic=(obs, goals, requests), target_critic=(obs, goals, requests), actor=(obs, goals, candidates))['params']
    params['modules_target_critic'] = params['modules_critic']
    return CandidateIQL(rng=key, network=TrainState.create(modules, params, tx=optax.adam(cfg['lr'])), config=flax.core.FrozenDict({k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}))

@jax.jit
def lavl_actions(model, observations, goals, keys):
    return jax.lax.map(lambda x: model.sample_actions(x[0], x[1], seed=x[2], temperature=0.0), (observations, goals, keys))
