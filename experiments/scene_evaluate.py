"""Run native Scene episodes with deterministic resets and per-episode recovery."""
import argparse
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[1])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
import importlib
import json
import os
from pathlib import Path
import sys
import time
from functools import cached_property
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import numpy as np
import jax
jax.config.update('jax_default_matmul_precision', 'highest')
import gymnasium as gym
from experiments.scene_config import CFG, path, replicas, fold_is_validation
from experiments.scene_data import OUT, SEM, EXEC, METHODS, MASK, SCALE, NAMES, OPERATION_TOLERANCES, option_caps, semantics, inside, goal_hit, candidate_requests, action_features, observation_features, request_target, request_diagnostic, seed, save_json
from experiments.scene_train import actor_features, load_model

def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value

def make_env():
    module, name = CFG['environment']['class'].rsplit('.', 1)
    base = getattr(importlib.import_module(module), name)

    class SeededActionSpace(base):

        @cached_property
        def action_space(self):
            return super().action_space

    def factory():
        env = SeededActionSpace(**CFG['environment']['kwargs'])
        return gym.wrappers.TimeLimit(env, max_episode_steps=CFG['environment']['horizon'])

    class IndependentEpisodes(gym.Wrapper):

        def reset(self, *, seed=None, options=None):
            self.env.close()
            self.env = factory()
            self.env.action_space.seed(seed)
            return self.env.reset(seed=seed, options=options)
    return IndependentEpisodes(factory())

def hand_clear(ob):
    return bool(ob[14] / 10 >= EXEC['clear_hand_z'] and ob[18] < EXEC['maximum_contact'] and (ob[17] < EXEC['maximum_gripper_observation']))

class LocalExecution:

    def __init__(self, actor, mean, std, support, handover=True):
        self.actor = actor
        self.mean = mean
        self.std = std
        self.support = support
        self.handover = handover
        self.caps = option_caps()
        self.action_calls = 0

    def start(self, ob, goal, request):
        self.request = json_value(request)
        self.k = int(request['skill'])
        self.u = request_target(semantics(ob), request)
        self.goal = goal
        self.phase = 0
        self.phase_steps = 0
        self.elapsed = 0
        self.clear_count = 0
        self.reached_at = None
        self.finished = False
        self.reason = None
        self.initial = semantics(ob)
        self.best_error = np.inf
        self.cube_postcondition = None
        self.drawer_postcondition = None
        if self.k == NAMES.index('drawer') and self.u[5] > SEM['drawer_open_threshold'] and inside(self.initial):
            predicted = self.initial[:3] + np.asarray(self.support['beta']) * (self.u[5] - self.initial[5])
            margin = SEM['goal_region_margin']
            slack = SEM['candidate_duplicate_tolerance']
            final_closure = bool(inside(goal) and abs(self.u[5] - goal[5]) <= margin + slack and (np.linalg.norm(predicted - goal[:3]) <= margin + slack))
            self.cube_postcondition = goal[:3] if final_closure else predicted
            self.drawer_postcondition = float(goal[5] if final_closure else self.u[5])
            self.request.update(closure_mode='final_goal' if final_closure else 'local_transport', cube_postcondition=self.cube_postcondition.tolist(), drawer_postcondition=self.drawer_postcondition)

    def action(self, ob):
        x = actor_features(np.asarray(ob, np.float32), semantics(ob), self.k, self.u, self.phase, self.mean, self.std)
        action = np.asarray(self.actor(x), np.float64)
        assert np.isfinite(action).all()
        self.action_calls += 1
        return action

    def observe(self, ob):
        self.elapsed += 1
        s = semantics(ob)
        error = float(np.linalg.norm((s - self.u) * MASK[self.k]))
        self.best_error = min(error, self.best_error)
        if self.phase == 0:
            accepted = error < OPERATION_TOLERANCES[self.k]
            if self.cube_postcondition is not None:
                margin = SEM['goal_region_margin']
                accepted = abs(s[5] - self.drawer_postcondition) < margin and np.linalg.norm(s[:3] - self.cube_postcondition) < margin
            if accepted:
                self.reached_at = self.elapsed
                if self.handover:
                    self.phase = 1
                    self.phase_steps = 0
                    self.clear_count = 0
                else:
                    self.finished = True
                    self.reason = 'effect_reached'
        else:
            self.phase_steps += 1
            self.clear_count = self.clear_count + 1 if hand_clear(ob) else 0
            if self.clear_count >= EXEC['clear_frames']:
                self.finished = True
                self.reason = 'handover_clear'
            elif self.phase_steps >= EXEC['handover_steps']:
                self.finished = True
                self.reason = 'handover_limit'
        if self.elapsed >= self.caps[self.k] and (not self.finished):
            self.finished = True
            self.reason = 'request_limit'

    def result(self, ob, reason=None):
        return dict(request=self.request, actions=self.elapsed, initial=self.initial.tolist(), final=semantics(ob).tolist(), target=self.u.tolist(), reached_at=self.reached_at, phase=self.phase, best_error=float(self.best_error), reason=reason or self.reason or 'episode_end', handover_clear=self.clear_count >= EXEC['clear_frames'], hand_clear_at_end=hand_clear(ob))

def native_goal_for_scoring(env, task):
    target = env.unwrapped.task_infos[task - 1]['goal']
    return np.r_[target['block_xyzs'][0], target['button_states'], target['drawer_pos'], target['window_pos']].astype(float)

def probe_target(probe, s, support):
    if probe in NAMES[:2]:
        k = NAMES.index(probe)
        return dict(skill=k, target=float(1 - s[k + 3]))
    if probe == 'drawer':
        return dict(skill=NAMES.index(probe), target=float(support['drawer_open']))
    if probe == 'window':
        return dict(skill=NAMES.index(probe), target=float(SEM['window_endpoints'][1]))
    if probe == 'cube_drawer':
        center = max(support['centers'], key=lambda x: x['count'])
        return dict(skill=NAMES.index('cube'), target=np.asarray(center['relative']) + np.asarray(support['beta']) * s[5])
    assert probe == 'cube_table'
    data = json.loads((OUT / 'data/probe_targets.json').read_text())
    return dict(skill=NAMES.index('cube'), target=np.asarray(data['cube_table']))

def probe(replica, probe_type, development=False, resets=None):
    assert probe_type in CFG['probes']['types']
    if not development and CFG.get('enforce_device_placement', True):
        assert jax.default_backend() == CFG['evaluation']['backends']['structured']
    count = CFG['evaluation']['probe_resets_per_type'] if resets is None else resets
    if not development:
        assert count == CFG['evaluation']['probe_resets_per_type']
    start_seed = CFG['seeds']['development_start'] if development else CFG['seeds']['probe_start']
    dest = OUT / ('development/probes' if development else 'probes') / f'replica_{replica}' / probe_type
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / 'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (dest / 'summary.json').exists():
        old = json.loads((dest / 'summary.json').read_text())
        assert old['complete'] and old['episodes'] == count
        return old
    actor, model = load_model('actor', replica, development)
    with np.load(path('public_data')) as z:
        mean = z['mean']
        std = z['std']
    support = json.loads((OUT / 'data/support.json').read_text())
    env = make_env()
    records = []
    for offset in range(count):
        reset_seed = start_seed + offset
        file = dest / f'episode_{reset_seed}.json'
        if file.exists():
            old = json.loads(file.read_text())
            assert not old['error']
            records.append(old)
            continue
        identity = f'probe/{replica}/{probe_type}/{reset_seed}'
        reservation = reserve_reset(identity, reset_seed, development)
        np.random.seed(reset_seed)
        env.action_space.seed(reset_seed)
        ob, info = env.reset(seed=reset_seed, options={'task_id': CFG['probes']['context_task']})
        goal = semantics(info['goal'])
        initial_observation = np.asarray(ob, np.float32)
        steps = 0
        options = []
        attempted = False
        done = False
        effect = False
        handover = False
        request = None
        while steps < CFG['environment']['horizon'] and (not done):
            s = semantics(ob)
            prerequisite = False
            if probe_type in ('drawer', 'cube_drawer') and s[3] < 0.5:
                request = dict(skill=0, target=1.0)
                prerequisite = True
            elif probe_type == 'cube_drawer' and s[5] >= SEM['drawer_open_threshold']:
                request = dict(skill=2, target=float(support['drawer_open']))
                prerequisite = True
            elif probe_type == 'window' and s[4] < 0.5:
                request = dict(skill=1, target=1.0)
                prerequisite = True
            else:
                request = probe_target(probe_type, s, support)
                attempted = True
            execution = LocalExecution(actor, mean, std, support)
            execution.start(ob, goal, request)
            while not execution.finished and steps < CFG['environment']['horizon']:
                action = execution.action(ob)
                ob, _, terminated, truncated, info = env.step(action)
                steps += 1
                assert np.isfinite(ob).all()
                execution.observe(ob)
                if terminated or truncated:
                    done = True
                    break
            result = execution.result(ob)
            result['prerequisite'] = prerequisite
            options.append(result)
            if attempted:
                effect = execution.reached_at is not None
                handover = execution.clear_count >= EXEC['clear_frames']
                break
        result = dict(identity=identity, replica=replica, probe_type=probe_type, reset=offset, reset_seed=reset_seed, reservation=reservation, attempted=attempted, prerequisite_success=attempted, effect_reached=effect, handover_clear=handover, actions=steps, options=options, error='')
        save_json(file, json_value(result))
        records.append(result)
    env.close()
    result = dict(complete=True, replica=replica, probe_type=probe_type, episodes=count, attempted=sum((r['attempted'] for r in records)), effect_reached=sum((r['effect_reached'] for r in records)), handover_clear=sum((r['handover_clear'] for r in records)), errors=0)
    save_json(dest / 'summary.json', result)
    return result
from contextlib import closing
from experiments.evaluation_cache import completed_summary, evaluation_root
from experiments.scene_planner import full_plan

def reserve_reset(identity, reset_seed, development=False):
    dest = evaluation_root(OUT, 'scene') / ('development' if development else 'evaluation')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'resets.jsonl').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        count = sum((bool(line.strip()) for line in stream))
        if development:
            assert count < CFG['development']['reset_limit'], 'Scene development reset budget'
        stream.write(json.dumps(dict(index=count + 1, identity=identity, reset_seed=reset_seed, time=time.time())) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return count + 1

def choose_request(method, ob, goal, support, high, mean, std):
    s = semantics(ob)
    if method in ('full', 'no_handover', 'point'):
        request = full_plan(s, goal, support, point=method == 'point')
        if request is None or method == 'point':
            return request
        kinds, targets, valid = candidate_requests(s, goal, support)
        k = int(request['skill'])
        u = request_target(s, request)
        error = np.linalg.norm((targets[0] - u) * MASK[k], axis=-1)
        eligible = valid[0] & (kinds[0] == k) & (error <= SEM['candidate_duplicate_tolerance'])
        assert eligible.any(), 'Explicit planner request is absent from the shared candidate interface'
        index = int(np.argmin(np.where(eligible, error, np.inf)))
        canonical = targets[0, index]
        request['target'] = canonical[:3] if k == NAMES.index('cube') else float(canonical[k + 3])
        return request
    assert method == 'skill_iql'
    kinds, targets, valid = candidate_requests(s, goal, support)
    candidates = action_features(s[None, None, :], kinds, targets, support)
    x = observation_features(np.asarray(ob, np.float32)[None, :], s[None, :], mean, std, support['beta'])
    scores = np.asarray(high.scores(x, goal[None, :] * SCALE, candidates))[0]
    assert np.isfinite(scores).all()
    if not valid.any():
        return None
    selected = int(np.argmax(np.where(valid[0], scores, -np.inf)))
    k = int(kinds[0, selected])
    u = targets[0, selected]
    target = u[:3] if k == 4 else float(u[k + 3])
    return dict(skill=k, target=target, selected_score=float(scores[selected]), legal_candidates=int(valid.sum()))

def _cached_episode(file, identity, offset, reset_seed, settings_file):
    if not file.exists():
        return None
    record = json.loads(file.read_text())
    if record['error']:
        return None
    if (record['identity'], record['reset'], record['reset_seed']) != (identity, offset, reset_seed):
        raise ValueError(f'Episode identity mismatch: {file}')
    return record

def evaluate(method, replica, task, development=False, resets=None):
    assert method in METHODS and 0 <= replica < replicas() and (task in CFG['environment']['tasks'])
    backend = CFG['evaluation']['backends']['lavl' if method == 'lavl' else 'structured']
    if not development and CFG.get('enforce_device_placement', True) and (jax.default_backend() != backend):
        raise RuntimeError(f'The formal {method} evaluation requires {backend}')
    count = CFG['evaluation']['resets_per_task'] if resets is None else resets
    if not development:
        assert count == CFG['evaluation']['resets_per_task']
    start_seed = CFG['seeds']['development_start'] if development else CFG['seeds']['evaluation_start']
    dest = evaluation_root(OUT, 'scene') / ('development/evaluation' if development else 'evaluation') / method / f'replica_{replica}' / f'task_{task}'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _evaluate(dest, method, replica, task, development, count, start_seed)

def _evaluate(dest, method, replica, task, development, count, start_seed):
    with np.load(path('public_data')) as z:
        mean = z['mean']
        std = z['std']
    support = json.loads((OUT / 'data/support.json').read_text())
    actor = None
    high = None
    bindings = {}
    if method == 'lavl':
        high, info = load_model('lavl', replica, development)
    else:
        actor, info = load_model('actor', replica, development)
        if method == 'skill_iql':
            high, info = load_model('iql', replica, development)
    settings = dict(method=method, replica=replica, task=task, resets=count, reset_seed_start=start_seed, horizon=CFG['environment']['horizon'], reset_interface='fresh native instance with a persistent seeded action-space object', development=development, backend=jax.default_backend(), precision='highest', public_observations_only=True)
    settings_file = dest / 'settings.json'
    if settings_file.exists():
        assert json.loads(settings_file.read_text()) == settings
    else:
        save_json(settings_file, settings)
    records = {}
    pending = []
    for offset in range(count):
        reset_seed = start_seed + offset
        file = dest / f'episode_{reset_seed}.json'
        identity = f'{method}/{replica}/{task}/{reset_seed}'
        record = _cached_episode(file, identity, offset, reset_seed, settings_file)
        if record is None:
            pending.append((offset, reset_seed, file, identity))
        else:
            records[offset] = record
    summary = completed_summary(dest, count)
    if summary and (not pending):
        return summary
    if (dest / 'summary.json').exists():
        save_json(dest / 'summary.json', dict(settings, complete=False))
    started = time.monotonic()
    if pending:
        with closing(make_env()) as env:
            for offset, reset_seed, file, identity in pending:
                records[offset] = _run_episode(env, settings, actor, high, mean, std, support, offset, reset_seed, file, identity)
    records = [records[i] for i in range(count)]
    assert len(records) == count and (not any((r['error'] for r in records)))
    result = dict(settings, complete=True, episodes=count, successes=sum((r['official_success'] for r in records)), success_rate=float(np.mean([r['official_success'] for r in records])), mean_C_H=float(np.mean([r['C_H'] for r in records])), errors=0, wall_seconds=time.monotonic() - started, completed_at=time.time())
    save_json(dest / 'summary.json', result)
    return result

def _run_episode(env, settings, actor, high, mean, std, support, offset, reset_seed, file, identity):
    method, replica = (settings['method'], settings['replica'])
    task, development = (settings['task'], settings['development'])
    reservation = reserve_reset(identity, reset_seed, development)
    np.random.seed(reset_seed)
    env.action_space.seed(reset_seed)
    ob, info = env.reset(seed=reset_seed, options={'task_id': task})
    ob = np.asarray(ob, np.float32)
    raw_goal = np.asarray(info['goal'], np.float32)
    goal = semantics(raw_goal)
    initial_observation = ob.copy()
    observations = [ob.copy()]
    actions = []
    skills = []
    options = []
    active = None
    steps = 0
    success = False
    error = ''
    zero_actions = 0
    baseline_calls = 0
    policy_seed = int(np.random.SeedSequence([seed('lavl' if method == 'lavl' else 'actor', replica, 'evaluation', development), task, reset_seed]).generate_state(1)[0])
    if method == 'lavl':

        @jax.jit
        def baseline_action(o, g, key):
            return high.sample_actions(o, g, seed=key, temperature=0.0)
    try:
        while steps < settings['horizon']:
            if method == 'lavl':
                action = np.asarray(baseline_action(ob, raw_goal, jax.random.fold_in(jax.random.PRNGKey(policy_seed), steps)), np.float64)
                baseline_calls += 1
                k = -1
            else:
                if active is None:
                    request = choose_request(method, ob, goal, support, high, mean, std)
                    if request is not None:
                        if method == 'skill_iql':
                            request['post_selection_diagnostic'] = request_diagnostic(semantics(ob), goal, request, support)
                        active = LocalExecution(actor, mean, std, support, handover=method != 'no_handover')
                        active.start(ob, goal, request)
                if active is None:
                    action = np.zeros(env.action_space.shape)
                    zero_actions += 1
                    k = -1
                else:
                    action = active.action(ob)
                    k = active.k
            assert np.isfinite(action).all()
            ob, _, terminated, truncated, info = env.step(action)
            ob = np.asarray(ob, np.float32)
            steps += 1
            assert np.isfinite(ob).all()
            observations.append(ob.copy())
            actions.append(action)
            skills.append(k)
            success = bool(info['success'])
            if active is not None:
                active.observe(ob)
                if active.finished or success or terminated or truncated:
                    options.append(active.result(ob, 'native_success' if success else None))
                    active = None
            if success or terminated or truncated:
                break
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        if active is not None:
            options.append(active.result(ob, 'exception'))
    native_goal = native_goal_for_scoring(env, task)
    final = semantics(ob)
    consistent = bool(goal_hit(final, native_goal, CFG['environment']['success_tolerance'] + CFG['environment']['scoring_slack']))
    if success and (not consistent):
        error = error or 'Native/public endpoint mismatch'
    record = dict(identity=identity, method=method, replica=replica, task=task, reset=offset, reset_seed=reset_seed, policy_seed=policy_seed, reservation=reservation, official_success=int(success), actions=steps, C_H=steps if success else settings['horizon'], error=error, initial_observation=initial_observation.tolist(), raw_goal=raw_goal.tolist(), public_goal=goal.tolist(), native_goal_for_scoring=native_goal.tolist(), initial=semantics(initial_observation).tolist(), final=final.tolist(), native_check=consistent, options=options, baseline_calls=baseline_calls, actor_calls=sum((o['actions'] for o in options)), zero_actions=zero_actions, parent_calls=0)
    if offset in CFG['evaluation']['trace_reset_offsets']:
        trace = file.with_suffix('.npz')
        np.savez_compressed(trace, observations=np.asarray(observations), actions=np.asarray(actions), skills=np.asarray(skills))
    save_json(file, json_value(record))
    print(json.dumps({k: record[k] for k in ('identity', 'official_success', 'actions', 'error')}), flush=True)
    if error:
        raise RuntimeError(error)
    return record
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replica', type=int, required=True)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--task', type=int)
    parser.add_argument('--probe', choices=CFG['probes']['types'])
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--resets', type=int)
    args = parser.parse_args()
    if args.probe:
        probe(args.replica, args.probe, args.development, args.resets)
    else:
        evaluate(args.method, args.replica, args.task, args.development, args.resets)
