"""Portable unit tests for core planners, event windows, and cache guards."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_check_method_core_and_studies():
    import check_method

    ev = check_method.event_window_checks()
    assert all(ev.values())
    pz = check_method.puzzle_checks()
    assert pz['effect_solutions'] == 64 and pz['controller_cases'] == 2
    sc = check_method.scene_checks()
    assert sc['goal_reached_in_effect_model']
    assert sc['necessary_correction_before_lock']
    assert sc['native_goal_tolerance_preserved']
    st = check_method.studies_checks()
    assert st['puzzle_4x4_rank'] == 12 and st['puzzle_4x4_nullity'] == 4
    assert st['action_models_and_pddl']
    assert st['debouncer_suppresses_2step_burst']


def test_scene_planner_tolerance_rule():
    from experiments.scene_data import NAMES
    from experiments.scene_planner import full_plan

    support = json.loads((ROOT / 'examples/scene/data/support.json').read_text(encoding='utf-8'))
    state = np.array([0.45, 0.05, 0.025, 1.0, 0.0, -0.06, 0.0])
    goal = state.copy()
    goal[3] = 0.0
    goal[5] = 0.0
    # Outside 4 cm tolerance: must move drawer before locking button0
    assert full_plan(state, goal, support)['skill'] == NAMES.index('drawer')
    # Inside 4 cm tolerance: restores button0 directly without reopening drawer
    state[5] = -0.03
    assert full_plan(state, goal, support) == dict(skill=0, target=0.0)


def test_evaluation_cache_rejects_error_rows(tmp_path):
    import gzip
    from experiments.evaluation_cache import cached_task, completed_summary

    summary_file = tmp_path / 'summary.json'
    summary_file.write_text(json.dumps({'complete': True, 'errors': 1, 'episodes': 1}), encoding='utf-8')
    assert completed_summary(tmp_path, expected=1) is None
    summary_file.write_text(json.dumps({'complete': True, 'errors': 0, 'episodes': 1}), encoding='utf-8')
    assert completed_summary(tmp_path, expected=1) is not None

    marker = tmp_path / 'task_000_complete.json'
    episodes = tmp_path / 'task_000_episodes.csv.gz'
    with gzip.open(episodes, 'wt', newline='', encoding='utf-8') as f:
        f.write('task,reset,error\n0,0,boom\n')
    marker.write_text(json.dumps({'complete': True, 'errors': 0}), encoding='utf-8')
    assert cached_task(tmp_path, 0, resets=1) is None

    with gzip.open(episodes, 'wt', newline='', encoding='utf-8') as f:
        f.write('task,reset,error\n0,0,\n')
    loaded = cached_task(tmp_path, 0, resets=1)
    assert loaded is not None and len(loaded) == 1


def test_readme_study_clis_and_schemas():
    import subprocess
    from experiments.studies.puzzle_4x4_eval import generate_4x4_tasks
    from experiments.studies.puzzle_board_scaling import build_lightsout_matrix
    from experiments.studies.puzzle_drop_columns import _evaluation_jobs

    # Every documented Appendix D CLI exits 0 on --help (using PYTHONDONTWRITEBYTECODE=1)
    env = {**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    study_mods = [
        'experiments.baselines',
        'experiments.studies.puzzle_model_learning',
        'experiments.studies.puzzle_planning_eval',
        'experiments.studies.puzzle_board_scaling',
        'experiments.studies.puzzle_4x4_train',
        'experiments.studies.puzzle_4x4_eval',
        'experiments.studies.puzzle_drop_columns',
        'experiments.studies.scene_preconditions',
        'experiments.studies.scene_scaling',
        'experiments.studies.noisy_dictionary',
        'experiments.studies.observation_debounce',
    ]
    for mod in study_mods:
        proc = subprocess.run(
            [sys.executable, '-m', mod, '--help'],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f'{mod} --help failed:\n{proc.stderr}'

    # Direct script invocation also works for scene_scaling (sys.path before _compat)
    proc_direct = subprocess.run(
        [sys.executable, str(ROOT / 'experiments/studies/scene_scaling.py'), '--help'],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc_direct.returncode == 0, proc_direct.stderr

    # 4x4 task loader resolves examples/puzzle_4x4/tasks_4x4.json without writing to examples/
    suite = generate_4x4_tasks(build_lightsout_matrix(4, 4))
    assert len(suite['official']) == 5 and len(suite['new_targets_reachable']) == 120

    # Abstain-only dropped-column jobs schedule zero ORS fallback jobs
    abstain_jobs = _evaluation_jobs(masks_per_d=1, fallback='abstain')
    assert abstain_jobs and all(j['policy_mode'] == 'rref_abstain' for j in abstain_jobs)


def test_neural_actors_when_jax_installed():
    pytest.importorskip('jax')
    pytest.importorskip('flax')
    import check_method

    res = check_method.neural_checks()
    assert res['puzzle_actor'] and res['scene_actor']
