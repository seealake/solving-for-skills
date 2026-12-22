"""Portable unit tests for Appendix D.1 action models, PDDL export, and Fast Downward guards."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies.action_models import (
    build_oracle_puzzle_model,
    export_pddl,
    gf2_rank,
    learn_conditional_sam,
    learn_gf2,
    learn_nsam_linear,
    pack_bits,
    predict_csam_batch,
    predict_nsam_batch,
    unpack_bits,
    verify_csam_model_on_true_actions,
)
from experiments.studies.fd_planner import (
    DOWNWARD_PY,
    FD_CONFIGS,
    FastDownwardError,
    PlanCache,
    _find_plan_files_desc,
    solve_with_fast_downward,
    verify_model_plan,
)
from experiments.studies.puzzle_board_scaling import build_lightsout_matrix


def test_pack_unpack_and_gf2_rank():
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=(32, 24), dtype=np.uint8)
    assert np.array_equal(unpack_bits(pack_bits(bits), 24), bits)
    assert gf2_rank(build_lightsout_matrix(4, 4)) == 12
    assert gf2_rank(build_lightsout_matrix(4, 5)) == 20
    assert gf2_rank(build_lightsout_matrix(4, 6)) == 24
    assert gf2_rank(build_lightsout_matrix(8, 8)) == 64


def test_xor_nsam_and_csam_learners_on_synthetic_board():
    proto = build_lightsout_matrix(2, 2)  # 4-bit full-rank board
    n = len(proto)
    rng = np.random.default_rng(123)
    transitions = []
    for j in range(n):
        b_pre = rng.integers(0, 2, size=(12, n), dtype=np.uint8)
        b_post = b_pre ^ proto[j]
        transitions.append((b_pre, b_post))

    gf2 = learn_gf2(transitions, n=n)
    assert gf2['invertible'] and np.array_equal(gf2['prototypes'], proto)

    nsam = learn_nsam_linear(transitions, n=n)
    test_states = rng.integers(0, 2, size=(10, n), dtype=np.uint8)
    for j in range(n):
        applicable, pred, max_err = predict_nsam_batch(nsam, test_states, j)
        assert np.all(applicable) and np.all(max_err < 1e-6)
        assert np.array_equal(pred, test_states ^ proto[j])

    csam = learn_conditional_sam(transitions, n=n, known_empty_pre=False, antecedent_mode='k1')
    app_c, pred0 = predict_csam_batch(csam, test_states, 0)
    assert app_c.shape == (len(test_states),) and pred0.shape == test_states.shape
    check = verify_csam_model_on_true_actions(csam, proto, test_states)
    assert 0.0 <= check['mean_transition_accuracy'] <= 1.0
    assert 0.0 <= check['mean_applicability'] <= 1.0

    csam_safe = learn_conditional_sam(
        transitions, n=n, known_empty_pre=False, antecedent_mode='k1', strict_safety_guards=True
    )
    check_safe = verify_csam_model_on_true_actions(csam_safe, proto, test_states)
    assert check_safe['mean_applicability'] <= check['mean_applicability'] + 1e-9

    from experiments.studies.action_models import verify_hypercube_convex_hull
    hull = verify_hypercube_convex_hull(transitions[0][0], test_states)
    assert hull['tested_unseen'] >= 0
    if hull['tested_unseen'] > 0:
        assert hull['fraction_outside'] == 1.0 and hull['min_separating_margin'] >= 1


def test_pddl_export_and_plan_verification():
    proto = np.eye(4, dtype=np.uint8)
    model = build_oracle_puzzle_model(proto)
    start = np.array([0, 0, 0, 0], dtype=np.uint8)
    goal = np.array([1, 0, 1, 0], dtype=np.uint8)
    dom, prob = export_pddl(model, start, goal)
    assert '(define (domain' in dom and '(define (problem' in prob
    assert verify_model_plan(model, start, goal, [0, 2])
    assert not verify_model_plan(model, start, goal, [0])


def test_fd_driver_error_raises_and_is_not_cached(tmp_path):
    proto = np.eye(3, dtype=np.uint8)
    model = build_oracle_puzzle_model(proto)
    start = np.array([0, 0, 0], dtype=np.uint8)
    goal = np.array([1, 0, 0], dtype=np.uint8)
    cache = PlanCache(tmp_path / 'cache.sqlite')
    fake_missing = tmp_path / 'missing_fast_downward.py'
    with patch('experiments.studies.fd_planner.DOWNWARD_PY', fake_missing):
        with pytest.raises(FastDownwardError):
            solve_with_fast_downward(model, start, goal, cache=cache)
    with cache._connect() as conn:
        assert conn.execute('SELECT COUNT(*) FROM plans').fetchone()[0] == 0


def test_fd_timeout_with_bytes_output_does_not_typeerror(tmp_path):
    proto = np.eye(3, dtype=np.uint8)
    model = build_oracle_puzzle_model(proto)
    start = np.array([0, 0, 0], dtype=np.uint8)
    goal = np.array([1, 0, 0], dtype=np.uint8)
    exc = subprocess.TimeoutExpired(cmd=['fd'], timeout=1.0, output=b'partial stdout', stderr=b'partial stderr')
    with patch('experiments.studies.fd_planner.subprocess.run', side_effect=exc):
        res = solve_with_fast_downward(model, start, goal, config='lama_first', timeout_s=1.0)
    assert res['status'] == 'timeout' and not res['solved']


def test_find_plan_files_desc_orders_anytime_plans(tmp_path):
    base = tmp_path / 'sas_plan'
    (tmp_path / 'sas_plan.1').write_text('(act_0)\n', encoding='utf-8')
    (tmp_path / 'sas_plan.10').write_text('(act_0)\n', encoding='utf-8')
    (tmp_path / 'sas_plan.2').write_text('(act_0)\n', encoding='utf-8')
    ordered = [p.name for p in _find_plan_files_desc(tmp_path, base)]
    assert ordered == ['sas_plan.10', 'sas_plan.2', 'sas_plan.1']


@pytest.mark.skipif(not DOWNWARD_PY.is_file(), reason='Fast Downward binary not installed')
@pytest.mark.parametrize('config', FD_CONFIGS)
def test_live_fast_downward_on_puzzle_effects(config):
    from experiments.studies.puzzle_planning_eval import load_all_221_tasks, load_dictionary

    proto, _ = load_dictionary()
    model = build_oracle_puzzle_model(proto)
    task = next(t for t in load_all_221_tasks() if t['rank'] == 2)
    start, goal = task['init_bits'], task['goal_bits']
    res = solve_with_fast_downward(model, start, goal, config=config, timeout_s=10.0)
    assert res['solved'] and verify_model_plan(model, start, goal, res['actions'])
