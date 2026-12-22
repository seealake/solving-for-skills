"""Puzzle execution controls and environment variants."""
from dataclasses import dataclass
import numpy as np

def bits(observation, n):
    value = np.asarray(observation)
    if value.shape != (19 + 4 * n,) or not np.all(np.isfinite(value)):
        raise ValueError('Invalid public observation shape or nonfinite values')
    pairs = value[19:].reshape(n, 4)[:, :2]
    if np.any(np.abs(pairs.sum(axis=1) - 1) > 1e-05) or np.any(np.abs(pairs[:, 0] - pairs[:, 1]) < 0.5):
        raise ValueError('Invalid public semantic one-hot')
    return np.argmax(pairs, axis=1).astype(np.uint8)

def semantic_progress(inverse, goal, clean_start, clean_end, perceived_start, perceived_end):
    """Report actual and observed residual changes separately; never infer one from the other."""
    inverse = np.asarray(inverse, dtype=np.uint8)
    goal = np.asarray(goal, dtype=np.uint8)

    def residual(value):
        return None if value is None else int((inverse @ (np.asarray(value, dtype=np.uint8) ^ goal) & 1).sum())
    cs, ce, ps, pe = map(residual, [clean_start, clean_end, perceived_start, perceived_end])
    known = cs is not None and ce is not None
    perceived_known = ps is not None and pe is not None
    return dict(clean_start_residual='' if cs is None else cs, clean_end_residual='' if ce is None else ce, perceived_start_residual='' if ps is None else ps, perceived_end_residual='' if pe is None else pe, clean_gain_known=int(known), clean_gain=cs - ce if known else '', perceived_gain_known=int(perceived_known), perceived_gain=ps - pe if perceived_known else '')

def gf2_inverse(matrix):
    matrix = np.asarray(matrix, dtype=np.uint8) & 1
    n = len(matrix)
    a = np.concatenate([matrix.copy(), np.eye(n, dtype=np.uint8)], axis=1)
    for c in range(n):
        pivots = np.flatnonzero(a[c:, c])
        if not len(pivots):
            raise ValueError('Singular effect matrix')
        p = c + int(pivots[0])
        a[[c, p]] = a[[p, c]]
        for r in range(n):
            if r != c and a[r, c]:
                a[r] ^= a[c]
    result = a[:, n:]
    assert np.array_equal(result @ matrix & 1, np.eye(n, dtype=np.uint8))
    return result

def topology(n, variant):
    if variant not in [1, 2]:
        raise ValueError('Explicit topology variant required')
    powers = [0, 1, 3] if variant == 1 else [0, 1, 2, 3, 5]
    matrix = np.zeros((n, n), dtype=np.uint8)
    for j in range(n):
        for k in powers:
            matrix[(j + k) % n, j] ^= 1
    return matrix

@dataclass
class Invocation:
    scheduled_q: int
    issued_k: int
    start_step: int
    end_step: int
    termination: str
    option_actions: int
    start_rank: int
    terminal_rank: object
    perceived_start_bits: object
    perceived_end_bits: object
    sweep_id: int

class ExperimentalController:

    def __init__(self, actor, prototypes, inverse, *, method, initial_cursor, rng, horizon=48, permutation=None, centers=None, zero_fallback=False):
        from experiments.puzzle_evaluation_config import BASELINES
        if method in BASELINES + ['ORS', 'ORS_parent_1M']:
            raise ValueError('Pure baseline cannot use the effect controller')
        self.actor = actor
        self.prototypes = np.asarray(prototypes, dtype=np.uint8)
        self.inverse = np.asarray(inverse, dtype=np.uint8)
        self.n = len(self.inverse)
        assert np.array_equal(self.inverse @ self.prototypes.T & 1, np.eye(self.n, dtype=np.uint8))
        self.method = method
        self.zero_fallback = zero_fallback
        self.cursor = initial_cursor
        self.initial_cursor = initial_cursor
        self.rng = rng
        self.horizon = horizon
        self.permutation = permutation
        self.centers = centers
        self.failed = set()
        self.queue = []
        self.active = None
        self.age = 0
        self.previous = None
        self.start_bits = None
        self.start_rank = None
        self.start_step = 0
        self.steps = 0
        self.source = None
        self.finished = False
        self.sweep_id = 0
        self.invocations = []
        self.actor_actions = 0
        self.base_actions = 0
        self.zero_actions = 0

    def rank(self, state, goal):
        x = self.inverse @ (state ^ goal) & 1
        return (int(x.sum()), np.flatnonzero(x).tolist())

    def close(self, termination, current, rank):
        q, k = self.active
        self.invocations.append(Invocation(q, k, self.start_step, self.steps, termination, self.age, self.start_rank, rank, self.start_bits.tolist(), None if current is None else current.tolist(), self.sweep_id))
        self.active = None
        self.age = 0
        if termination != 'episode-end-noevent':
            self.cursor = (q + 1) % self.n
        if termination == 'timeout':
            self.failed.add(q)
            if self.queue and self.queue[0] == q:
                self.queue.append(self.queue.pop(0))
        elif termination == 'event':
            self.failed.clear()
            self.queue = []
            self.sweep_id += 1

    def choose(self, useful, obs):
        if self.method == 'B1':
            if not self.queue:
                self.queue = sorted(useful, key=lambda j: (j - self.initial_cursor) % self.n)
            return self.queue[0]
        if self.method == 'B2':
            return int(self.rng.choice(useful))
        available = [j for j in useful if j not in self.failed]
        if not available:
            self.failed.clear()
            self.sweep_id += 1
            available = useful
        if self.method == 'B3':
            return int(self.rng.choice(available))
        if self.method == 'B4':
            position = np.asarray(obs)[12:15] / 10 + np.array([0.425, 0.0, 0.0])
            return min(available, key=lambda j: (float(np.linalg.norm(position - self.centers[j])), j))
        return min(available, key=lambda j: (j - self.cursor) % self.n)

    def base(self, obs, goal, fn, *, zero=False):
        zero = zero or self.zero_fallback
        action = np.zeros(5, dtype=np.float32) if zero else np.asarray(fn(obs, goal))
        if not np.all(np.isfinite(action)):
            raise FloatingPointError('Nonfinite fallback action')
        self.source = 'ZERO' if zero else 'ORS'
        self.steps += 1
        if zero:
            self.zero_actions += 1
        else:
            self.base_actions += 1
        return action

    def option(self, obs):
        action = np.asarray(self.actor(obs, self.prototypes[self.active[1]]))
        if not np.all(np.isfinite(action)):
            raise FloatingPointError('Nonfinite actor action')
        self.age += 1
        self.steps += 1
        self.actor_actions += 1
        self.source = 'OPTION'
        return np.clip(action, -1, 1)

    def step(self, obs, goal, base, *, done=False):
        if self.finished:
            raise RuntimeError('Controller called after episode end')
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(goal)):
            raise FloatingPointError('Nonfinite policy input')
        try:
            current = bits(obs, self.n)
            target = bits(goal, self.n)
        except ValueError:
            if self.active is not None:
                self.close('invalid-abort', None, None)
            self.failed.clear()
            self.queue = []
            self.previous = None
            self.sweep_id += 1
            if done:
                self.finished = True
                return None
            return self.base(obs, goal, base)
        delta = None if self.previous is None else self.previous ^ current
        self.previous = current.copy()
        rank, useful = self.rank(current, target)
        if self.source in ['ORS', 'ZERO'] and delta is not None and np.any(delta):
            self.failed.clear()
            self.queue = []
            self.sweep_id += 1
        if self.active is not None:
            delayed = self.method == 'delayed_event_feedback'
            event_delta = self.start_bits ^ current if delayed else delta
            boundary = not delayed or self.age >= self.horizon or done
            if boundary and event_delta is not None and np.any(event_delta):
                self.close('event', current, rank)
                if done:
                    self.finished = True
                    return None
        if self.active is not None and self.age >= self.horizon:
            self.close('timeout', current, rank)
            if done:
                self.finished = True
                return None
            if self.method != 'skip_timeout_fallback':
                return self.base(obs, goal, base, zero=self.method == 'zero_timeout_fallback')
        if done:
            if self.active is not None:
                self.close('episode-end-noevent', current, rank)
            self.finished = True
            return None
        if self.active is not None:
            return self.option(obs)
        if rank == 0:
            return self.base(obs, goal, base)
        q = self.choose(useful, obs)
        k = q if self.permutation is None else int(self.permutation[q])
        self.active = (q, k)
        self.start_bits = current.copy()
        self.start_rank = rank
        self.start_step = self.steps
        self.age = 0
        return self.option(obs)

def make_env(environment, variant=0, *, collection=False):
    import gymnasium as gym
    from ogbench.manipspace.envs.puzzle_env import PuzzleEnv

    class ExperimentPuzzle(PuzzleEnv):

        def initialize_episode(self):
            if self._mode == 'data_collection':
                return super().initialize_episode()
            import mujoco
            self._data.qpos[self._arm_joint_ids] = self._home_qpos
            mujoco.mj_kinematics(self._model, self._data)
            initial = self.cur_task_info['init_button_states'].copy()
            target = self.cur_task_info['goal_button_states'].copy()
            saved_qpos = self._data.qpos.copy()
            saved_qvel = self._data.qvel.copy()
            self.initialize_arm()
            self._cur_button_states = target.copy()
            self._apply_button_states()
            mujoco.mj_forward(self._model, self._data)
            for _ in range(5):
                action = self.action_space.sample()
                action[-1] = 1
                self.step(action)
            self._cur_button_states = target.copy()
            self._apply_button_states()
            self._cur_goal_ob = self.compute_oracle_observation() if self._use_oracle_rep else self.compute_observation()
            self._cur_goal_rendered = self.render() if self._render_goal else None
            self._data.qpos[:] = saved_qpos
            self._data.qvel[:] = saved_qvel
            self.initialize_arm()
            self._cur_button_states = initial.copy()
            self._target_button_states = target.copy()
            self._apply_button_states()
            self.pre_step()
            mujoco.mj_forward(self._model, self._data)
            self.post_step()
            self._success = False

        @property
        def action_space(self):
            if not hasattr(self, '_cached_action_space'):
                self._cached_action_space = super().action_space
            return self._cached_action_space

        def add_objects(self, arena):
            super().add_objects(arena)
            if variant in [3, 4]:
                angle = 0 if variant == 3 else np.deg2rad(10)
                scale = 0.9 if variant == 3 else 0.8
                rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                center = np.array([0.425, 0.0])
                for j in range(self._num_buttons):
                    body = arena.find('body', f'buttonbox_{j}')
                    body.pos[:2] = center + scale * rotation @ (np.asarray(body.pos[:2]) - center)

        def post_step(self):
            if variant not in [1, 2]:
                return super().post_step()
            matrix = topology(self._num_buttons, variant)
            for j in range(self._num_buttons):
                previous = self._prev_ob_info[f'privileged/button_{j}_pos'][0]
                current = self._data.joint(f'buttonbox_joint_{j}').qpos[0]
                if previous > -0.02 and current <= -0.02:
                    self._cur_button_states ^= matrix[:, j]
            self._apply_button_states()
            successes = self._compute_successes()
            self._success = successes[self._target_button] if self._mode == 'data_collection' else all(successes)
    env_type = environment.replace('puzzle_', '')
    env = ExperimentPuzzle(env_type=env_type, mode='data_collection' if collection else 'task', terminate_at_goal=not collection)
    return gym.wrappers.TimeLimit(env, max_episode_steps=1001 if collection else 1000)
