"""Evaluate composition tasks and primitive probes with paired resets."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results/composition/pipeline/jax_cache'))
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import argparse
from collections import defaultdict, deque
import csv
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[1])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
import gzip
import json
from pathlib import Path
import pickle
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import flax
import jax
jax.config.update('jax_default_matmul_precision', 'highest')
import numpy as np
from experiments.composition_data import OUT, seed, write_json
from experiments.composition_models import create, sharsa_batch
from experiments.puzzle_execution import bits, make_env
METHODS = {'ALG-B1-local': ('actor', 'H'), 'Skill-IQL-H': ('iql', 'H'), 'Skill-IQL-R': ('iql', 'R'), 'Sem-SHARSA-H': ('sharsa', 'H'), 'Sem-SHARSA-R': ('sharsa', 'R')}

def reset_token(task, probe=False):
    if probe:
        return 4000 + task['task']
    if task['panel'] == 'primary':
        return 1000 + 12 * task['rank'] + task['block']
    return (3000 if task['panel'] == 'development' else 2000) + task['task']

def model_dir(kind, view, replica, development=False):
    return OUT / ('development' if development else 'training') / (kind + '_' + ('shared' if kind == 'actor' else view)) / f'replica_{replica}'

def load_model(kind, view, replica, prototypes, development=False):
    directory = model_dir(kind, view, replica, development)
    summary = json.loads((directory / 'summary.json').read_text())
    path = ROOT / summary['checkpoint']
    assert summary['complete']
    if summary.get('reused_local_actor'):
        assert kind == 'actor' and (not development)
        with path.open('rb') as f:
            saved = pickle.load(f)
        model = create('actor', summary['seed'], prototypes)
        params = flax.serialization.from_state_dict(model.network.params, saved['actor']['params'])
        return (model.replace(network=model.network.replace(params=jax.device_put(params), opt_state=None)), summary)
    with gzip.open(path, 'rb') as f:
        saved = pickle.load(f)
    assert (saved['kind'], saved['view'], saved['replica']) == (kind, view, replica)
    if not development:
        assert saved['updates'] == (20000 if kind == 'actor' else 1000000)
    model = create(kind, saved['seed'], prototypes)
    params = flax.serialization.from_state_dict(model.network.params, saved['agent']['network']['params'])
    model = model.replace(network=model.network.replace(params=jax.device_put(params), opt_state=None))
    if kind in ('iql', 'sharsa'):
        model = model.replace(rng=jax.device_put(saved['agent']['rng']))
    return (model, summary)

class LocalExecutor:
    """Common first-event/48-action/one-zero-action execution protocol.

    Only ALG receives an inverse. The learned selector receives raw state, goal
    bits and learned logits, with the same observed timeout feedback.
    """

    def __init__(self, actor, prototypes, goal, cursor, inverse=None, selector=None):
        assert (inverse is None) != (selector is None)
        self.actor = actor
        self.prototypes = prototypes
        self.goal = np.asarray(goal, np.uint8)
        self.cursor = cursor
        self.inverse = inverse
        self.selector = selector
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
        self.options.append(dict(invocation=len(self.options), requested=self.active, start_step=self.begin, end_step=self.steps, actions=self.age, termination=reason, start_bits=''.join(map(str, self.start)), end_bits=''.join(map(str, current)), realized_effect=''.join(map(str, self.start ^ current)), requested_effect_realized=int(np.array_equal(self.start ^ current, self.prototypes[self.active]))))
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
        current = bits(obs, 24)
        changed = self.previous is not None and (not np.array_equal(current, self.previous))
        self.previous = current.copy()
        if self.previous_source == 'zero' and changed:
            self.queue = []
            self.failed.clear()
        if self.active is not None:
            if changed:
                self.close(current, 'event')
            elif self.age >= 48:
                self.close(current, 'timeout')
                if not done and (not np.array_equal(current, self.goal)):
                    self.steps += 1
                    self.zero_actions += 1
                    self.previous_source = 'zero'
                    return np.zeros(5, np.float32)
        if done or np.array_equal(current, self.goal):
            if self.active is not None:
                self.close(current, 'episode-end-noevent')
            return None
        if self.active is None:
            if self.inverse is not None:
                if not self.queue:
                    useful = np.flatnonzero(self.inverse @ (current ^ self.goal) & 1)
                    self.queue = sorted(map(int, useful), key=lambda j: (j - self.cursor) % 24)
                if not self.queue:
                    raise RuntimeError('Nonterminal state with no algebraic residual')
                chosen = self.queue[0]
            else:
                scores = np.asarray(self.selector(obs, self.goal.astype(np.float32)))
                self.selector_calls += 1
                if scores.shape != (24,) or not np.all(np.isfinite(scores)):
                    raise FloatingPointError('Invalid learned selector')
                if len(self.failed) == 24:
                    self.failed.clear()
                available = [j for j in range(24) if j not in self.failed]
                chosen = max(available, key=lambda j: (float(scores[j]), -j))
            self.active = chosen
            self.begin = self.steps
            self.start = current.copy()
            self.age = 0
        action = np.asarray(self.actor(obs, self.prototypes[self.active].astype(np.float32)))
        if action.shape != (5,) or not np.all(np.isfinite(action)):
            raise FloatingPointError('Invalid local action')
        self.steps += 1
        self.age += 1
        self.actor_calls += 1
        self.previous_source = 'actor'
        return np.clip(action, -1, 1)

def csv_gz(path, rows, fields=None):
    temp = path.with_name(path.name + '.tmp')
    with gzip.open(temp, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)
from contextlib import ExitStack
from experiments.evaluation_cache import cached_task, completed_summary, evaluation_root

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=list(METHODS), required=True)
    p.add_argument('--replica', type=int, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--development', action='store_true')
    p.add_argument('--probe', action='store_true')
    p.add_argument('--dev-tasks', type=int, default=2)
    a = p.parse_args()
    kind, view = METHODS[a.method]
    if a.probe and a.method != 'ALG-B1-local':
        raise ValueError('Primitive probes are shared, not duplicated')
    if a.batch_size < 1:
        p.error('--batch-size must be positive')
    if kind != 'sharsa' and a.batch_size != 1:
        raise ValueError('Local CPU evaluation uses one independent environment per worker')
    if not a.development:
        assert 0 <= a.replica < 8 and 0 <= a.shard < (1 if a.probe else 8)
    with np.load(OUT / 'data/dictionary.npz') as d:
        prototypes = d['prototypes']
        inverse = d['inverse']
    model, binding = load_model(kind, view, a.replica, prototypes, a.development)
    actor = actor_binding = None
    if kind == 'actor':
        actor = model
        actor_binding = binding
    if kind == 'iql':
        actor, actor_binding = load_model('actor', 'H', a.replica, prototypes, a.development)
    if a.probe:
        tasks = json.loads((OUT / 'tasks/probes.json').read_text())
        resets = 1
        horizon = 48
        if a.development:
            tasks = tasks[:min(a.dev_tasks, 24)]
    else:
        tasks = json.loads((OUT / 'tasks/tasks.json').read_text())
        tasks = [t for t in tasks if t['panel'] == 'development'][:a.dev_tasks] if a.development else [t for t in tasks if t['panel'] != 'development'][a.shard * 12:(a.shard + 1) * 12]
        resets = 1 if a.development else 20
        horizon = 1000
    output = evaluation_root(OUT, 'composition') / ('development_evaluation' if a.development else 'evaluation') / a.method / f'replica_{a.replica}' / ('probes' if a.probe else f'shard_{a.shard}')
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(method=a.method, replica=a.replica, shard=a.shard, probe=a.probe, development=a.development, seed=binding['seed'], actor_seed=actor_binding['seed'] if actor_binding else None, backend=jax.default_backend(), matrix_precision='highest', batch_size=a.batch_size, task_ids=[t['task'] for t in tasks], resets=resets, max_actions=horizon, unrestricted_model_calls=0, parent_calls=0, goal_source='public observation decoder', rng='fold_in(PRNGKey(episode_policy_seed), primitive_step); scalar-shaped lax.map calls')
    with (output / 'evaluation.lock').open('a') as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _evaluate(a, output, settings, tasks, model, actor, actor_binding, prototypes, inverse, stack)

def _evaluate(a, output, settings, tasks, model, actor, actor_binding, prototypes, inverse, stack):
    kind = METHODS[a.method][0]
    resets, horizon = (settings['resets'], settings['max_actions'])
    if (output / 'settings.json').exists():
        assert json.loads((output / 'settings.json').read_text()) == settings
    else:
        write_json(output / 'settings.json', settings)
    started = time.monotonic()
    pending = deque()
    episode_rows = defaultdict(list)
    option_rows = defaultdict(list)
    event_rows = defaultdict(list)
    for task in tasks:
        tid = task['task']
        rows = cached_task(output, tid, resets)
        if rows is None:
            pending.extend(((task, index) for index in range(resets)))
        else:
            episode_rows[tid] = rows
    if not pending and completed_summary(output, len(tasks) * resets):
        return
    if (output / 'summary.json').exists():
        write_json(output / 'summary.json', dict(settings, complete=False))
    envs = []
    if pending:
        for _ in range(a.batch_size):
            env = make_env('puzzle_4x6')
            stack.callback(env.close)
            envs.append(env)
    slots = [None] * len(envs)
    reference_path = OUT / 'tasks/reset_references.json'
    references = json.loads(reference_path.read_text()) if reference_path.exists() else {}

    def new_slot(i):
        if not pending:
            slots[i] = None
            return
        task, reset = pending.popleft()
        tid = task['task']
        purpose = 73 if a.probe else 71
        token = reset_token(task, a.probe)
        reset_seed = seed(purpose, 0, token, reset)
        action_seed = seed(purpose + 1, 0, token, reset)
        env = envs[i]
        env.action_space.seed(action_seed)
        obs, info = env.reset(seed=reset_seed, options={'task_info': {k: np.asarray(task[k], np.uint8) for k in ('init_button_states', 'goal_button_states')}})
        obs = np.asarray(obs, np.float32)
        goal = np.asarray(info['goal'], np.float32)
        assert np.array_equal(bits(obs, 24), task['init_button_states']) and np.array_equal(bits(goal, 24), task['goal_button_states'])
        ref = references.get(f"{('probe' if a.probe else 'task')}:{tid}:{reset}")
        if ref:
            assert np.max(np.abs(obs - np.asarray(ref['observation']))) <= 1e-06
        cursor = int(np.random.default_rng(seed(75, 0, token, reset)).integers(24))
        controller = None
        if actor is not None and (not a.probe):
            controller = LocalExecutor(actor.actions, prototypes, task['goal_button_states'], cursor, inverse=inverse if kind == 'actor' else None, selector=model.scores if kind == 'iql' else None)
        slots[i] = dict(task=task, reset=reset, obs=obs, info=info, actions=0, events=0, error='', success=False, reset_seed=reset_seed, action_space_seed=action_seed, cursor=cursor, policy_seed=seed(76 if not a.development else 1076, a.replica, token, reset), controller=controller, goal=np.asarray(task['goal_button_states'], np.float32), start=time.monotonic(), key=None)
        if kind == 'sharsa':
            slots[i]['keys'] = np.asarray(jax.vmap(lambda t: jax.random.fold_in(jax.random.PRNGKey(slots[i]['policy_seed']), t))(np.arange(horizon, dtype=np.uint32)))
    for i in range(len(slots)):
        new_slot(i)
    if kind == 'sharsa':

        def actions_batch():
            example = next((s for s in slots if s is not None))
            obs = np.stack([(s or example)['obs'] for s in slots])
            goals = np.stack([(s or example)['goal'] for s in slots])
            keys = np.stack([(s or example)['keys'][(s or example)['actions']] for s in slots])
            return np.asarray(sharsa_batch(model, obs, goals, keys))
    while any((s is not None for s in slots)):
        batch_actions = actions_batch() if kind == 'sharsa' else None
        for i, s in enumerate(slots):
            if s is None:
                continue
            task = s['task']
            tid = task['task']
            done = False
            before = bits(s['obs'], 24)
            try:
                if kind == 'sharsa':
                    action = batch_actions[i]
                elif a.probe:
                    action = np.asarray(actor.actions(s['obs'], prototypes[task['effect']].astype(np.float32)))
                else:
                    action = s['controller'].action(s['obs'])
                if action is None:
                    raise RuntimeError('Policy stopped without an official terminal transition')
                if np.shape(action) != (5,) or not np.all(np.isfinite(action)):
                    raise FloatingPointError('Nonfinite/illegal action')
                obs, _, terminated, truncated, info = envs[i].step(np.clip(action, -1, 1))
                s['obs'] = np.asarray(obs, np.float32)
                s['info'] = info
                s['actions'] += 1
                after = bits(s['obs'], 24)
                delta = before ^ after
                if np.any(delta):
                    s['events'] += 1
                    coord = inverse @ delta & 1
                    event_rows[tid].append(dict(task=tid, reset=s['reset'], step=s['actions'], effect=''.join(map(str, delta)), effect_weight=int(coord.sum()), residual_before=int((inverse @ (before ^ s['goal'].astype(np.uint8)) & 1).sum()), residual_after=int((inverse @ (after ^ s['goal'].astype(np.uint8)) & 1).sum())))
                official = bool(info.get('success', False))
                public = bool(np.array_equal(after, s['goal']))
                if official != public:
                    raise RuntimeError('Official/public goal disagreement')
                s['success'] = official
                done = bool(official or terminated or truncated or (s['actions'] >= horizon) or (a.probe and np.any(delta)))
                if done and s['controller'] is not None:
                    s['controller'].action(s['obs'], done=True)
            except Exception as exc:
                s['error'] = type(exc).__name__ + ': ' + str(exc)
                done = True
            if not done:
                continue
            controller = s['controller']
            last = bits(s['obs'], 24) if not s['error'] else None
            row = dict(method=a.method, replica=a.replica, task=tid, reset=s['reset'], panel='probe' if a.probe else task['panel'], condition='primitive' if a.probe else task['condition'], rank=1 if a.probe else task['rank'], block=task.get('block', task.get('effect')), reset_seed=s['reset_seed'], action_space_seed=s['action_space_seed'], policy_seed=s['policy_seed'], initial_cursor=s['cursor'], official_success=int(s['success'] and (not s['error'])), public_success=int(last is not None and np.array_equal(last, s['goal'])), actions=s['actions'], C_H=s['actions'] if s['success'] and (not s['error']) else horizon, error=s['error'], termination='error' if s['error'] else 'goal' if s['success'] else 'first_event' if a.probe and s['events'] else 'budget', semantic_events=s['events'], option_invocations=len(controller.options) if controller else 1 if a.probe else 0, actor_forwards=controller.actor_calls if controller else s['actions'] if a.probe else 0, selector_forwards=controller.selector_calls if controller else 0, sharsa_policy_calls=s['actions'] if kind == 'sharsa' else 0, zero_actions=controller.zero_actions if controller else 0, ORS_forwards=0, parent_calls=0, unrestricted_actor_calls=0, verified_reused_local_actor_calls=(controller.actor_calls if controller else s['actions'] if a.probe else 0) if actor_binding and actor_binding.get('reused_local_actor') else 0, wall_seconds=time.monotonic() - s['start'])
            if a.probe:
                realized = None if last is None else last ^ np.asarray(task['init_button_states'], np.uint8)
                row.update(requested=task['effect'], context=task['context'], accurate_effect=int(realized is not None and np.array_equal(realized, prototypes[task['effect']])), realized_effect='' if realized is None else ''.join(map(str, realized)))
            episode_rows[tid].append(row)
            if controller:
                for option in controller.options:
                    start_bits = np.array(list(map(int, option['start_bits'])), np.uint8)
                    end_bits = np.array(list(map(int, option['end_bits'])), np.uint8)
                    before_rank = int((inverse @ (start_bits ^ s['goal'].astype(np.uint8)) & 1).sum())
                    after_rank = int((inverse @ (end_bits ^ s['goal'].astype(np.uint8)) & 1).sum())
                    option_rows[tid].append(dict(task=tid, reset=s['reset'], **option, start_residual=before_rank, end_residual=after_rank, residual_gain=before_rank - after_rank, actual_effect_weight=int((inverse @ (start_bits ^ end_bits) & 1).sum())))
                assert controller.steps == s['actions'] or bool(s['error'])
                assert controller.actor_calls + controller.zero_actions == controller.steps
            if len(episode_rows[tid]) == resets:
                stem = f'task_{tid:03d}'
                files = []
                marker = output / f'{stem}_complete.json'
                if marker.exists():
                    write_json(marker, dict(complete=False))
                for name, rows, fields in [('options', option_rows[tid], ['task', 'reset', 'invocation']), ('events', event_rows[tid], ['task', 'reset', 'step']), ('episodes', episode_rows[tid], None)]:
                    path = output / f'{stem}_{name}.csv.gz'
                    csv_gz(path, rows, fields if not rows else None)
                    files.append(path)
                errors = sum((bool(row['error']) for row in episode_rows[tid]))
                write_json(marker, dict(complete=not errors, errors=errors))
                if errors:
                    raise RuntimeError(f'{errors} evaluation errors in {stem}; retry this shard')
                print('TASK_COMPLETE', a.method, a.replica, tid, flush=True)
            new_slot(i)
    flat = [r for rows in episode_rows.values() for r in rows]
    assert len(flat) == len(tasks) * resets
    result = dict(settings, complete=True, episodes=len(flat), official_success=sum((int(r['official_success']) for r in flat)) / len(flat), mean_C_H=float(np.mean([float(r['C_H']) for r in flat])), errors=sum((bool(r['error']) for r in flat)), wall_seconds=time.monotonic() - started)
    assert result['errors'] == 0
    write_json(output / 'summary.json', result)
    print('EVALUATION_COMPLETE', json.dumps(result), flush=True)
if __name__ == '__main__':
    main()
