"""Portable unit tests for Appendix D.2 GF(2) RREF solver and shard aggregation."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies.gf2_rref import (
    GF2RREFSystem,
    RankDeficientPlannerExecutor,
    decode_semantic_bits,
)
from experiments.studies.puzzle_board_scaling import build_lightsout_matrix
from experiments.studies.puzzle_drop_columns import generate_drop_masks
from experiments.studies.shard_utils import completed_shard, load_episodes, publish_summary


def test_rref_ranks_across_lightsout_boards():
    expected = {
        (4, 4): (12, 4),
        (5, 5): (23, 2),
        (4, 5): (20, 0),
        (4, 6): (24, 0),
        (6, 6): (36, 0),
        (8, 8): (64, 0),
    }
    for (r, c), (rank, nullity) in expected.items():
        rref = GF2RREFSystem(build_lightsout_matrix(r, c))
        assert (rref.rank, rref.nullity) == (rank, nullity)
        assert rref.nullspace_basis.shape == (nullity, r * c)
        if nullity > 0:
            prod = (rref.nullspace_basis @ rref.prototypes) & 1
            assert np.all(prod == 0)


def test_rref_min_weight_and_unreachable_certification():
    proto = build_lightsout_matrix(4, 4)
    rref = GF2RREFSystem(proto)
    rng = np.random.default_rng(42)

    for _ in range(40):
        x = rng.integers(0, 2, size=16, dtype=np.uint8)
        delta = (x @ proto) & 1
        assert rref.is_reachable(delta)
        ok_p, x_part = rref.solve(delta, mode='particular')
        ok_m, x_min = rref.solve(delta, mode='min_weight')
        assert ok_p and ok_m and x_part is not None and x_min is not None
        assert np.array_equal((x_part @ proto) & 1, delta)
        assert np.array_equal((x_min @ proto) & 1, delta)
        assert int(x_min.sum()) <= int(x_part.sum())
        assert int(x_min.sum()) <= int(x.sum())

    found_unreach = False
    for i in range(16):
        e_i = np.zeros(16, dtype=np.uint8)
        e_i[i] = 1
        if not rref.is_reachable(e_i):
            assert rref.solve(e_i, mode='particular') == (False, None)
            assert rref.solve(e_i, mode='min_weight') == (False, None)
            found_unreach = True
            break
    assert found_unreach


def test_drop_masks_and_abstain_executor():
    masks = generate_drop_masks(2, 10)
    assert len(masks) == 10
    assert all(len(m) == 2 and m == sorted(m) for m in masks)

    proto = np.eye(4, dtype=np.uint8)[:3]  # drop skill 3
    rref = GF2RREFSystem(proto)
    goal = np.array([0, 0, 0, 1], dtype=np.uint8)
    obs = np.zeros(19 + 4 * 4, dtype=np.float32)
    obs[19::4] = 1.0  # all zeros initially -> delta = [0,0,0,1] unreachable
    assert np.array_equal(decode_semantic_bits(obs, 4), np.zeros(4, dtype=np.uint8))

    ctrl = RankDeficientPlannerExecutor(
        actor_fn=lambda o, e: np.zeros(5, dtype=np.float32),
        rref=rref,
        goal_bits=goal,
        cursor=0,
        planner_mode='rref_min_weight',
        unreachable_policy='abstain',
    )
    act = ctrl.action(obs, obs)
    assert act is None and ctrl.certified_unreachable_at_start and ctrl.stop_reason == 'certified_unreachable'


def test_shard_utils_rejects_incomplete_and_publishes_atomically(tmp_path):
    shard_dir = tmp_path / 'shard_0'
    shard_dir.mkdir()
    episodes_file = shard_dir / 'episodes.csv.gz'
    summary_file = shard_dir / 'summary.json'

    rows = [
        {'panel': 'new_targets', 'planner': 'rref_min_weight', 'replica': 0,
         'task_id': 0, 'reset': r, 'error': ''}
        for r in range(20)
    ]
    with gzip.open(episodes_file, 'wt', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary_file.write_text(json.dumps({
        'complete': True, 'errors': 0, 'episodes': 20,
        'panel': 'new_targets', 'planner': 'rref_min_weight', 'replica': 0,
    }), encoding='utf-8')

    job = dict(
        shard_dir=str(shard_dir),
        panel='new_targets',
        planner='rref_min_weight',
        replica=0,
        tasks=[{'task_id': 0}],
    )
    loaded = completed_shard(job)
    assert loaded is not None and len(loaded[1]) == 20

    # Duplicate/missing reset fails validation
    bad_rows = rows[:-1] + [rows[0]]
    with gzip.open(episodes_file, 'wt', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(bad_rows)
    assert completed_shard(job) is None
    with pytest.raises(RuntimeError):
        load_episodes([job])

    out_dir = tmp_path / 'pub'
    out_dir.mkdir()
    publish_summary(out_dir, [{'a': 1}, {'a': 2}], {'complete': True, 'total_episodes': 20})
    assert json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))['total_episodes'] == 20
