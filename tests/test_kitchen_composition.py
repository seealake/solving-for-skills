"""Portable unit tests for Appendix D.5 Franka Kitchen precedence DAG and networks."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies import kitchen_composition as kmod


def test_formal_eval_uses_paper_cohort(monkeypatch):
    def record(**kwargs):
        assert kwargs['seeds'] == list(range(2501, 2507))
        return {'complete': True}

    monkeypatch.setattr(kmod, 'formal_eval', record)
    monkeypatch.setattr(sys, 'argv', ['kitchen_composition', 'formal-eval', '--shards-only'])
    kmod.main()


def test_pairwise_topological_order_recovery():
    # Total order: 0 < 1 < 2 < 3 < 4 < 5 < 6
    n = len(kmod.ALL_TASKS)
    counts = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            counts[i, j] = 10
    order = kmod.compute_topological_order(counts)
    assert list(order) == list(range(n))


def test_kitchen_models_forward_shapes_on_cpu():
    torch.manual_seed(0)
    bsz, cond_dim, act_dim = 2, 32, 9

    unet = kmod.ConditionalUnet1D(
        input_dim=act_dim,
        global_cond_dim=cond_dim,
        down_dims=(32, 64),
    )
    sample = torch.zeros(bsz, 16, act_dim)
    timesteps = torch.tensor([0, 5], dtype=torch.long)
    cond = torch.zeros(bsz, cond_dim)
    out = unet(sample, timesteps, global_cond=cond)
    assert out.shape == (bsz, 16, act_dim) and torch.isfinite(out).all()

    mlp = kmod.SkillMLPBC(cond_dim=cond_dim, chunk_len=8)
    out_mlp = mlp.predict_chunk(cond)
    assert out_mlp.shape == (bsz, 8, act_dim) and torch.isfinite(out_mlp).all()

    sched = kmod.make_cosine_schedule()
    sampled = kmod.ddim_sample(
        unet,
        global_cond=cond,
        schedule=sched,
        num_inference_steps=2,
        noise=torch.zeros(bsz, 16, act_dim),
    )
    assert sampled.shape == (bsz, 16, act_dim) and torch.isfinite(sampled).all()

    iql = kmod.GCIQL(cond_dim=cond_dim, chunk_len=8)
    out_iql = iql.predict_chunk(cond)
    assert out_iql.shape == (bsz, 8, act_dim) and torch.isfinite(out_iql).all()
