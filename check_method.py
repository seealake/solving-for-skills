"""Fast self-contained verification of core planners, controllers, and Appendix D modules."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np


def observation(bits):
    bits = np.asarray(bits, np.uint8)
    value = np.zeros(19 + 4 * len(bits), np.float32)
    value[19::4] = 1 - bits
    value[20::4] = bits
    return value


def event_window_checks():
    from experiments.puzzle_data import extract_events
    bits = np.zeros((71, 3), np.uint8)
    for action, effect in ((0, (1, 0, 0)), (3, (0, 1, 0)),
                           (55, (1, 0, 0)), (56, (0, 0, 1))):
        bits[action + 1:] ^= np.asarray(effect, np.uint8)
    events = extract_events(bits, start=100, horizon=48)
    np.testing.assert_array_equal(events['transition_index'], [100, 103, 155, 156])
    np.testing.assert_array_equal(events['window_start'], [100, 101, 108, 156])
    np.testing.assert_array_equal(events['gap'], [1, 3, 52, 1])
    for t, begin, effect in zip(events['transition_index'], events['window_start'], events['effects']):
        local = bits[begin - 100:t - 100 + 2]
        changes = local[1:] ^ local[:-1]
        assert not changes[:-1].any()
        np.testing.assert_array_equal(changes[-1], effect)
    assert len(extract_events(np.zeros((8, 3), np.uint8), 200, 48)['transition_index']) == 0
    return dict(approach_and_trigger_included=True, preceding_events_excluded=True,
                horizon_cap_checked=True, first_and_adjacent_events_checked=True)


def puzzle_checks():
    from experiments.puzzle_skill_iql import LocalExecutor, decode
    from experiments.puzzle_execution import gf2_inverse
    rng = np.random.default_rng(629)
    count = 0
    for environment in ('puzzle_4x5', 'puzzle_4x6'):
        path = ROOT / 'examples/puzzle_data' / environment / 'effect_dictionary.npz'
        with np.load(path, allow_pickle=False) as data:
            effects, inverse = data['prototypes'], data['inverse']
        n = len(effects)
        assert np.array_equal(gf2_inverse(effects.T), inverse)
        for _ in range(32):
            state, goal = rng.integers(0, 2, (2, n), dtype=np.uint8)
            requests = np.flatnonzero((inverse @ (state ^ goal)) & 1)
            final = state.copy()
            for j in requests:
                final ^= effects[j]
            assert np.array_equal(final, goal)
            count += 1
        calls = []

        def actor(obs, effect):
            calls.append(effect.copy())
            return np.ones(5, np.float32) * 0.1

        goal = np.zeros(n, np.uint8)
        state = effects[0] ^ effects[1]
        controller = LocalExecutor(actor, effects, goal, 0, inverse=inverse)
        for _ in range(48):
            assert np.allclose(controller.action(observation(state)), 0.1)
        assert np.array_equal(controller.action(observation(state)), np.zeros(5))
        assert controller.zero_actions == 1 and len(calls) == 48
        controller.action(observation(state))
        assert controller.active == 1
        state ^= effects[1]
        controller.action(observation(state))
        assert controller.active == 0
        state ^= effects[0]
        assert controller.action(observation(state), done=True) is None
        try:
            decode(np.full(19 + 4 * n, np.nan), n)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid observations were accepted')
    return dict(effect_solutions=count, controller_cases=2)


def scene_checks():
    from experiments.scene_data import (
        candidate_requests, request_target, inside, goal_hit, NAMES, MASK)
    from experiments.scene_planner import full_plan
    support = json.loads((ROOT / 'examples/scene/data/support.json').read_text())
    beta = np.asarray(support['beta'])
    state = np.array([0.45, 0.05, 0.025, 0.0, 0.0, 0.0, 0.0])
    goal = state.copy()
    goal[:3] = support['centers'][0]['relative']
    assert inside(goal)
    requests = []
    for _ in range(16):
        if goal_hit(state, goal):
            break
        request = full_plan(state, goal, support)
        assert request is not None
        k = int(request['skill'])
        target = request_target(state, request)
        kinds, candidates, valid = candidate_requests(state, goal, support)
        matches = valid[0] & (kinds[0] == k)
        matches &= np.linalg.norm((candidates[0] - target) * MASK[k], axis=-1) <= 1e-6
        assert matches.any()
        previous = state.copy()
        state += (target - state) * MASK[k]
        if k == NAMES.index('drawer') and inside(previous):
            state[:3] += beta * (state[5] - previous[5])
        requests.append(NAMES[k])
    assert goal_hit(state, goal), (state, goal, requests)
    assert requests[:2] == ['button0', 'drawer']
    assert 'cube' in requests
    state = np.array([0.45, 0.05, 0.025, 1.0, 0.0, -0.06, 0.0])
    goal = state.copy()
    goal[3] = 0.0
    goal[5] = 0.0
    assert full_plan(state, goal, support)['skill'] == NAMES.index('drawer')
    state[5] = -0.03
    assert full_plan(state, goal, support) == dict(skill=0, target=0.0)
    return dict(model_plan=requests, goal_reached_in_effect_model=True,
                necessary_correction_before_lock=True, native_goal_tolerance_preserved=True)


def studies_checks():
    from experiments.studies.puzzle_board_scaling import build_lightsout_matrix
    from experiments.studies.gf2_rref import GF2RREFSystem
    from experiments.studies.action_models import (
        build_oracle_puzzle_model, export_pddl, learn_gf2, learn_conditional_sam)
    from experiments.studies.observation_debounce import CausalBitDebouncer, apply_flip_mask

    # 1. Rank-deficient Puzzle 4x4 (rank 12, nullity 4) RREF solver + unreachability
    proto_4x4 = build_lightsout_matrix(4, 4)
    rref = GF2RREFSystem(proto_4x4)
    assert rref.rank == 12 and rref.nullity == 4
    rng = np.random.default_rng(2027)
    x_true = rng.integers(0, 2, size=16, dtype=np.uint8)
    delta = (x_true @ proto_4x4) & 1
    ok, x_min = rref.solve(delta, mode='min_weight')
    assert ok and x_min is not None and np.array_equal((x_min @ proto_4x4) & 1, delta)
    assert int(x_min.sum()) <= int(x_true.sum())

    # 2. Action model learners + PDDL export on a 4-bit toy XOR system
    toy_proto = np.eye(4, dtype=np.uint8)
    transitions = []
    for j in range(4):
        b_pre = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.uint8)
        b_post = b_pre ^ toy_proto[j]
        transitions.append((b_pre, b_post))
    gf2_fit = learn_gf2(transitions, n=4)
    assert gf2_fit['invertible'] and np.array_equal(gf2_fit['prototypes'], toy_proto)
    csam_fit = learn_conditional_sam(transitions, n=4, known_empty_pre=False, antecedent_mode='k1')
    assert csam_fit['n'] == 4
    oracle = build_oracle_puzzle_model(toy_proto)
    dom_str, prob_str = export_pddl(oracle, np.zeros(4, np.uint8), np.ones(4, np.uint8))
    assert '(define (domain' in dom_str and '(define (problem' in prob_str

    # 3. Causal 3-step observation debouncer suppresses isolated 1-step & 2-step bit flips
    clean_bits = np.zeros(24, dtype=np.uint8)
    obs = observation(clean_bits)
    debouncer = CausalBitDebouncer(window=3, n=24)
    _, b0 = debouncer.filter_obs(obs)
    assert np.array_equal(b0, clean_bits)
    flip = np.zeros(24, dtype=bool)
    flip[5] = True
    for _ in range(2):
        _, b_burst = debouncer.filter_obs(apply_flip_mask(obs, flip, 24))
        assert np.array_equal(b_burst, clean_bits)
    _, b_recover = debouncer.filter_obs(obs)
    assert np.array_equal(b_recover, clean_bits)

    return dict(
        puzzle_4x4_rank=int(rref.rank),
        puzzle_4x4_nullity=int(rref.nullity),
        action_models_and_pddl=True,
        debouncer_suppresses_2step_burst=True,
    )


def neural_checks():
    import jax
    import jax.numpy as jnp
    from experiments.composition_models import LocalGCActor
    from experiments.scene_train import PhaseActor, CONFIGS
    puzzle = LocalGCActor(hidden_dims=(256, 256), action_dim=5, layer_norm=True, const_std=True)
    obs, effect = jnp.zeros((2, 115)), jnp.zeros((2, 24))
    variables = puzzle.init(jax.random.PRNGKey(629), obs, effect)
    action = puzzle.apply(variables, obs, effect).mode()
    assert action.shape == (2, 5) and np.isfinite(np.asarray(action)).all()
    dimensions = json.loads((ROOT / 'examples/scene/data/summary.json').read_text())
    inputs = dimensions['observation_dim'] + 5 + 2 * dimensions['semantic_dim'] + 2
    scene = PhaseActor(tuple(CONFIGS['actor']['hidden_dims']), dimensions['action_dim'])
    x = jnp.zeros((2, inputs))
    variables = scene.init(jax.random.PRNGKey(630), x)
    action = scene.apply(variables, x)
    assert action.shape == (2, dimensions['action_dim']) and np.isfinite(np.asarray(action)).all()
    return dict(puzzle_actor=True, scene_actor=True, backend=jax.default_backend())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural', action='store_true')
    args = parser.parse_args()
    report = dict(
        event_windows=event_window_checks(),
        puzzle=puzzle_checks(),
        scene=scene_checks(),
        studies=studies_checks(),
    )
    if args.neural:
        report['neural'] = neural_checks()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
