"""Check the interfaces between data preparation, checkpoints and evaluation."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.puzzle_execution import ExperimentalController
from experiments.studies import noisy_dictionary as noisy
from experiments.studies import observation_debounce as debounce
from experiments.studies import puzzle_drop_columns as drop


def test_zero_fallback_preserves_nearest_and_cyclic_selection():
    proto = np.eye(2, dtype=np.uint8)
    obs = debounce.write_bits_to_obs(np.zeros(27), np.zeros(2), 2)
    goal = debounce.write_bits_to_obs(obs, np.ones(2), 2)
    for method, expected in [('full', 0), ('B4', 1)]:
        ctrl = ExperimentalController(
            lambda *_: np.ones(5), proto, proto, method=method, initial_cursor=0,
            centers=np.array([[0.5, 1., 0.], [0.425, 0., 0.]]),
            rng=np.random.default_rng(123), horizon=1, zero_fallback=True,
        )
        ctrl.step(obs, goal, None)
        assert ctrl.active[1] == expected
        np.testing.assert_array_equal(ctrl.step(obs, goal, None), np.zeros(5))
        assert ctrl.zero_actions == 1 and ctrl.base_actions == 0


def test_debounce_cache_checks_selector_and_fallback(tmp_path):
    cond = next(c for c in debounce.CONDITIONS if c['method'] == 'B4')
    rows = [dict(condition=cond['name'], method='B4', window=cond['window'], fallback='zero',
                 replica=0, task=t, reset=r, error='') for t in range(120) for r in range(20)]
    path = tmp_path / 'shard.csv.gz'
    debounce.atomic_write_csv_gz(path, rows, list(rows[0]))
    assert debounce._cached_rows(path, cond, 0, True)
    assert not debounce._cached_rows(path, cond, 0, False)
    rows[0]['method'] = 'zero_timeout_fallback'
    debounce.atomic_write_csv_gz(path, rows, list(rows[0]))
    assert not debounce._cached_rows(path, cond, 0, True)


def test_scene_cache_rejects_duplicate_resets_and_wrong_weights(tmp_path, monkeypatch):
    from experiments.studies import scene_preconditions as scene

    monkeypatch.setattr(scene, 'training_directory', lambda kind, replica: tmp_path)
    (tmp_path / 'checkpoint.pkl.gz').write_bytes(b'first')
    digest = scene._actor_digest(0)
    cond = scene.CONDITIONS[0]
    rows = [dict(condition=cond['name'], mode=cond['mode'], weights='1,40,10',
                 actor_sha256=digest, replica=0, task=t, reset=r, error='')
            for t in range(1, 6) for r in range(20)]
    path = tmp_path / 'scene.csv.gz'
    scene.atomic_write_csv_gz(path, rows, list(rows[0]))
    assert scene._cached_rows(path, cond, 0, digest)
    assert scene._cached_rows(path, dict(cond, weights=(1, 1, 1)), 0, digest) is None
    (tmp_path / 'checkpoint.pkl.gz').write_bytes(b'second')
    assert scene._cached_rows(path, cond, 0, scene._actor_digest(0)) is None
    rows[0] = rows[1]
    scene.atomic_write_csv_gz(path, rows, list(rows[0]))
    assert scene._cached_rows(path, cond, 0, digest) is None


def test_noisy_cache_requires_matching_actor_and_no_parent_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(noisy, 'OUT_DIR', tmp_path)
    board = 'puzzle_4x5'
    tasks = noisy._panel_tasks(board, 'official')
    checkpoint = noisy._actor_path(board, 0)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'local')
    rows = [dict(environment=board, panel='official', replica=0, task=t['task'], reset=r,
                 actor_sha256=hashlib.sha256(b'local').hexdigest()[:12], error='',
                 base_calls_while_unresolved=0, base_actions=0) for t in tasks for r in range(20)]
    path = tmp_path / 'noisy.csv.gz'
    noisy.atomic_write_csv_gz(path, rows, list(rows[0]))
    assert noisy._cached_rows(path, board, 'official', 0, tasks)
    checkpoint.write_bytes(b'changed')
    assert noisy._cached_rows(path, board, 'official', 0, tasks) is None
    checkpoint.write_bytes(b'local')
    rows[-1]['base_actions'] = 1
    noisy.atomic_write_csv_gz(path, rows, list(rows[0]))
    assert noisy._cached_rows(path, board, 'official', 0, tasks) is None


def test_noisy_actor_windows_filter_composites_and_nonfit_rows():
    events = dict(transition_index=np.arange(6) + 4, window_start=np.arange(6))
    labels = np.array([1, 0, -1, 0, 1, 0])
    windows = noisy.fit_windows(events, labels, np.array([1, 1, 1, 0, 1, 1], bool), 2)
    np.testing.assert_array_equal(windows['transition_index'], [5, 9, 4, 8])
    np.testing.assert_array_equal(windows['window_start'], [1, 5, 0, 4])
    np.testing.assert_array_equal(windows['true_label'], [0, 0, 1, 1])
    np.testing.assert_array_equal(windows['effect_offsets'], [0, 2, 4])


def test_ors_actor_restore_matches_upstream_module(tmp_path):
    jax = pytest.importorskip('jax')
    flax = pytest.importorskip('flax')
    from third_party.occupancy_reward_shaping.impls.utils.flax_utils import ModuleDict
    from third_party.occupancy_reward_shaping.impls.utils.networks import GCActor

    key = jax.random.PRNGKey(17)
    obs = np.linspace(-1, 1, 115, dtype=np.float32)
    goal = obs[::-1].copy()
    model = ModuleDict({'actor': GCActor(hidden_dims=(16, 16), action_dim=5)})
    params = model.init(key, actor=(obs, goal))['params']
    run = tmp_path / 'replica_0'
    run.mkdir()
    cfg = dict(agent_name='gciql', actor_hidden_dims=[16, 16], const_std=True)
    (run / 'flags.json').write_text(json.dumps(dict(env_name='puzzle-4x6-play-v0', seed=17, agent=cfg)))
    with (run / 'params_1000000.pkl').open('wb') as f:
        pickle.dump(dict(agent=dict(network=dict(params=flax.serialization.to_state_dict(params)))), f)
    env = SimpleNamespace(observation_space=SimpleNamespace(shape=(115,)), action_space=SimpleNamespace(shape=(5,)))
    actor, seed, local_seed, _ = drop.load_paired_ors_policy(0, env, tmp_path)
    assert (seed, local_seed) == (17, 2501)
    direct = model.apply({'params': params}, obs, goal, name='actor', temperature=0.).sample(seed=key)
    actual = actor.sample_actions(observations=obs, goals=goal, temperature=0., seed=key)
    np.testing.assert_allclose(actual, np.clip(direct, -1, 1), atol=1e-6)


def test_noisy_checkpoint_round_trip_without_play_data(tmp_path, monkeypatch):
    pytest.importorskip('jax')
    flax = pytest.importorskip('flax')
    from experiments import puzzle_train
    from utils.effect_actor import ActorSpec, create_extension, deterministic_actions

    monkeypatch.setattr(noisy, 'OUT_DIR', tmp_path)
    monkeypatch.setattr(noisy, 'OGBENCH_DIR', tmp_path)
    board = 'puzzle_4x5'
    obs = np.zeros((20, 99), dtype=np.float32)
    proto = np.eye(20, dtype=np.float32)
    np.savez(tmp_path / 'puzzle-4x5-noisy-v0.npz', observations=obs, actions=np.zeros((20, 5)))
    (tmp_path / 'dicts').mkdir()
    np.savez(tmp_path / 'dicts' / f'{board}.npz', prototypes=proto)
    np.savez(tmp_path / 'dicts' / f'{board}_fit.npz', transition_index=np.arange(20),
             window_start=np.arange(20), true_label=np.arange(20), effect_offsets=np.arange(21))
    states = []

    def initialize(*args):
        method, cfg, seed, sampling_seed = args[-4:]
        assert seed == noisy.sops_seed('training', board, model=0, axis=200)
        assert sampling_seed == noisy.sops_seed('training', board, model=0, axis=1200)
        spec = ActorSpec(observation_dim=99, effect_dim=20, action_dim=5)
        states.append(create_extension(seed, spec, method))
        return dict(actor=flax.serialization.to_state_dict(states[0].actor),
                    spec=asdict(spec), update_count=cfg['steps'])

    monkeypatch.setattr(puzzle_train, 'fit_windows', initialize)
    path = noisy.train_noisy_actor(board, 0)
    assert noisy.train_noisy_actor(board, 0) == path and len(states) == 1
    actor, _, digest = noisy.load_noisy_actor(board, 0)
    assert len(digest) == 64
    np.testing.assert_allclose(actor(obs[0], proto[0]), deterministic_actions(states[0], obs[:1], proto[:1])[0])


def test_missing_requested_csam_draw_stops_before_planning(tmp_path, monkeypatch):
    from experiments.studies import puzzle_planning_eval as study
    monkeypatch.setattr(study, 'OUT_DIR', tmp_path / 'planning')
    monkeypatch.setattr(study, 'SAVED_ACTION_MODELS', tmp_path / 'models')
    for fn in (study.run_stage1_abstract, study.run_stage1_official_csam):
        with pytest.raises(FileNotFoundError, match='puzzle_model_learning'):
            fn(csam_m_list=['8'], csam_draws=1)
    assert not list(tmp_path.rglob('summary.csv'))


def test_baseline_dispatch_runs_all_scene_shards(monkeypatch):
    from experiments import baselines
    calls = []
    monkeypatch.setattr(baselines.chunked_baselines, 'evaluate', lambda *args: calls.append(args))
    monkeypatch.setattr(sys, 'argv', ['baselines', 'evaluate', '--environment', 'scene',
                                      '--method', 'CTA', '--replica', '0'])
    pytest.importorskip('jax')
    baselines.main()
    assert calls == [('scene', 'CTA', 0, shard) for shard in range(5)]

