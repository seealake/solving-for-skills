"""Portable unit tests for Appendix D.3 Scene SAM preconditions and D.4 noise debouncing."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies.observation_debounce import (
    CausalBitDebouncer,
    apply_flip_mask,
    generate_flip_mask,
    write_bits_to_obs,
)
from experiments.studies.scene_preconditions import (
    _check_literals,
    _sam_intersection,
    plan_scene,
    propositions_from_sem,
)


def test_sam_precondition_intersection_and_planner():
    # Two synthetic pre-states where b0=1 and dopen=1 hold in both, while b1 varies
    s1 = np.array([0.45, 0.05, 0.025, 1.0, 0.0, -0.15, 0.0])
    s2 = np.array([0.45, 0.05, 0.025, 1.0, 1.0, -0.14, 0.0])
    sam_res = _sam_intersection(np.stack([s1, s2], axis=0))
    lits = sam_res['learned_literals']
    assert 'b0=1' in lits and 'dopen=1' in lits
    assert 'b1=1' not in lits and 'b1=0' not in lits
    assert _check_literals(propositions_from_sem(s1), lits)

    support = json.loads((ROOT / 'examples/scene/data/support.json').read_text(encoding='utf-8'))
    state = np.array([0.45, 0.05, 0.025, 0.0, 0.0, 0.0, 0.0])
    goal = state.copy()
    goal[:3] = support['centers'][0]['relative']
    req = plan_scene(state, goal, support)
    assert req is not None and int(req['skill']) == 0

    # Also exercise precondition_free mode and verify shipped Scene reset schema compatibility
    req_pf = plan_scene(state, goal, support, mode='precondition_free')
    assert req_pf is not None
    ref = json.loads((ROOT / 'examples/scene/resets/task_1/episode_46000.json').read_text(encoding='utf-8'))
    assert {'initial_observation', 'raw_goal', 'reset_seed'} <= set(ref)


def test_causal_bit_debouncer_burst_and_true_transition():
    from experiments.puzzle_execution import bits

    n = 24
    obs = np.zeros(19 + 4 * n, dtype=np.float32)
    clean = np.zeros(n, dtype=np.uint8)
    obs = write_bits_to_obs(obs, clean, n)

    # Verify apply_flip_mask flips the exact targeted bit even when given a uint8 mask
    flip_u8 = np.zeros(n, dtype=np.uint8)
    flip_u8[5] = 1
    flipped_bits = bits(apply_flip_mask(obs, flip_u8, n), n)
    expected = clean.copy()
    expected[5] = 1
    assert np.array_equal(flipped_bits, expected)

    deb = CausalBitDebouncer(window=3, n=n)
    _, b = deb.filter_obs(obs)
    assert np.array_equal(b, clean)

    # 2-step transient glitch on bit 3 is fully rejected
    flip = np.zeros(n, dtype=bool)
    flip[3] = True
    for _ in range(2):
        _, b = deb.filter_obs(apply_flip_mask(obs, flip, n))
        assert np.array_equal(b, clean)
    _, b = deb.filter_obs(obs)
    assert np.array_equal(b, clean)

    # 3 consecutive steps confirm a true state transition
    target = clean.copy()
    target[7] = 1
    target_obs = write_bits_to_obs(obs, target, n)
    for step in range(3):
        _, b = deb.filter_obs(target_obs)
        if step < 2:
            assert np.array_equal(b, clean)
        else:
            assert np.array_equal(b, target)


def test_noisy_dictionary_extract_events_synthetic():
    from experiments.studies.noisy_dictionary import extract_events

    n = 4
    obs = np.zeros((6, 19 + 4 * n), dtype=np.float32)
    seq = np.array([
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 1, 0],
    ], dtype=np.uint8)
    for i in range(len(seq)):
        obs[i] = write_bits_to_obs(obs[i], seq[i], n)
    terminals = np.array([False, False, False, True, False, True], dtype=bool)
    ev, starts, ends = extract_events({'observations': obs, 'terminals': terminals}, n)
    # Transition 3->4 crosses episode boundary and must be excluded
    assert list(ev['transition_index']) == [0, 2, 4]
    assert list(starts) == [0, 4] and list(ends) == [3, 5]


def test_burst_flip_mask_reproducible_and_bounded():
    m1 = generate_flip_mask('iid', 1, task_id=0, reset=0, n_steps=200, n=24)
    m2 = generate_flip_mask('iid', 1, task_id=0, reset=0, n_steps=200, n=24)
    assert m1.shape == (200, 24) and np.array_equal(m1, m2)
    m_burst = generate_flip_mask('burst', 3, task_id=0, reset=0, n_steps=200, n=24)
    assert m_burst.shape == (200, 24) and m_burst.dtype == np.bool_
