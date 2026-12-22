"""Appendix D.5: Franka Kitchen (mixed-v2) Compositional Generalization
with 1D Conditional U-Net Diffusion Policy (Chi et al., RSS 2023) & GC-IQL.

Standalone PyTorch + Gymnasium-Robotics pipeline for Franka Kitchen (Appendix D.5).
Install the Kitchen dependencies in the active environment or on PYTHONPATH.
MINARI_DATASETS_PATH points to the directory containing D4RL/kitchen.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results/studies/kitchen_composition"
DATA_ROOT = Path(os.environ.get("MINARI_DATASETS_PATH", ROOT / "datasets/minari")).expanduser()
DATA_HDF5 = DATA_ROOT / "D4RL/kitchen/mixed-v2/data/main_data.hdf5"
PAPER_SEEDS = tuple(range(2501, 2507))

ALL_TASKS: Tuple[str, ...] = (
    "bottom burner",
    "hinge cabinet",
    "kettle",
    "light switch",
    "microwave",
    "slide cabinet",
    "top burner",
)
NUM_TASKS = len(ALL_TASKS)
TASK_TO_IDX = {name: i for i, name in enumerate(ALL_TASKS)}
OFFICIAL_TARGET_4: Tuple[str, ...] = ("microwave", "kettle", "bottom burner", "light switch")

# Verified against gymnasium_robotics.envs.franka_kitchen.kitchen_env:
# observation[18:39] stores obj_qpos == mujoco.data.qpos[9:30].
OBS_ELEMENT_INDICES: Dict[str, np.ndarray] = {
    "bottom burner": np.array([11, 12], dtype=np.int64) + 9,
    "top burner": np.array([15, 16], dtype=np.int64) + 9,
    "light switch": np.array([17, 18], dtype=np.int64) + 9,
    "slide cabinet": np.array([19], dtype=np.int64) + 9,
    "hinge cabinet": np.array([20, 21], dtype=np.int64) + 9,
    "microwave": np.array([22], dtype=np.int64) + 9,
    "kettle": np.array([23, 24, 25, 26, 27, 28, 29], dtype=np.int64) + 9,
}
OBS_ELEMENT_GOALS: Dict[str, np.ndarray] = {
    "bottom burner": np.array([-0.88, -0.01], dtype=np.float32),
    "top burner": np.array([-0.92, -0.01], dtype=np.float32),
    "light switch": np.array([-0.69, -0.05], dtype=np.float32),
    "slide cabinet": np.array([0.37], dtype=np.float32),
    "hinge cabinet": np.array([0.0, 1.45], dtype=np.float32),
    "microwave": np.array([-0.75], dtype=np.float32),
    "kettle": np.array([-0.23, 0.75, 1.62, 0.99, 0.0, 0.0, -0.06], dtype=np.float32),
}
# Verified against kitchen_env.py:134-174 (observation[39:59] stores object joint velocities).
OBJ_VEL_INDICES: Dict[str, np.ndarray] = {
    "bottom burner": np.array([41, 42], dtype=np.int64),
    "top burner": np.array([45, 46], dtype=np.int64),
    "light switch": np.array([47, 48], dtype=np.int64),
    "slide cabinet": np.array([49], dtype=np.int64),
    "hinge cabinet": np.array([50, 51], dtype=np.int64),
    "microwave": np.array([52], dtype=np.int64),
    "kettle": np.array([53, 54, 55, 56, 57, 58], dtype=np.int64),
}
BONUS_THRESH = 0.3
NATIVE_HORIZON = 450
OBS_DIM = 59
ACTION_DIM = 9

OBJ_OBS_MASK = np.zeros((NUM_TASKS, OBS_DIM), dtype=np.float32)
OBJ_OBS_MASK[:, :18] = 1.0
for _k_idx, _name in enumerate(ALL_TASKS):
    OBJ_OBS_MASK[_k_idx, OBS_ELEMENT_INDICES[_name]] = 1.0
    OBJ_OBS_MASK[_k_idx, OBJ_VEL_INDICES[_name]] = 1.0

DIFFUSION_METHODS = ("uncond_diffusion", "gc_diffusion", "ours_skill_diffusion", "ours_factored_diffusion")
SKILL_METHODS = ("ours_skill_diffusion", "ours_factored_diffusion", "skill_mlp_bc", "ours_factored_mlp_bc")
GC_METHODS = ("gc_diffusion", "gc_iql_c1", "gc_iql_c8", "gc_mlp_bc")
MLP_METHODS = ("skill_mlp_bc", "ours_factored_mlp_bc", "gc_mlp_bc")

DIFF_T_O = 2
DIFF_T_P = 16
DIFF_T_A = 8
DIFF_STEPS = 100
DDIM_STEPS = 16

LOCAL_PROBES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("microwave", (), "microwave"),
    ("kettle", (), "kettle"),
    ("kettle_post_microwave", ("microwave",), "kettle"),
    ("bottom_burner", ("kettle",), "bottom burner"),
    ("top_burner", ("bottom burner",), "top burner"),
    ("light_switch", ("bottom burner",), "light switch"),
    ("slide_cabinet", ("bottom burner", "light switch"), "slide cabinet"),
    ("hinge_cabinet", ("bottom burner", "light switch", "slide cabinet"), "hinge cabinet"),
)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_env_constants() -> None:
    """Assert exact agreement with installed gymnasium_robotics constants."""
    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import (
        BONUS_THRESH as PKG_THRESH,
        OBS_ELEMENT_GOALS as PKG_GOALS,
        OBS_ELEMENT_INDICES as PKG_INDICES,
    )

    assert abs(float(PKG_THRESH) - BONUS_THRESH) < 1e-12
    assert set(PKG_GOALS.keys()) == set(ALL_TASKS)
    for k in ALL_TASKS:
        assert np.array_equal(PKG_INDICES[k] + 9, OBS_ELEMENT_INDICES[k]), k
        assert np.allclose(PKG_GOALS[k], OBS_ELEMENT_GOALS[k], atol=1e-6), k


def compute_obs_satisfaction(obs: np.ndarray) -> np.ndarray:
    """Return boolean mask (..., 7) of tasks within BONUS_THRESH in 59-D obs."""
    arr = np.asarray(obs, dtype=np.float32)
    out = np.zeros(arr.shape[:-1] + (NUM_TASKS,), dtype=bool)
    for k_idx, name in enumerate(ALL_TASKS):
        sl = OBS_ELEMENT_INDICES[name]
        goal = OBS_ELEMENT_GOALS[name]
        dist = np.linalg.norm(arr[..., sl] - goal, axis=-1)
        out[..., k_idx] = dist < BONUS_THRESH
    return out


def compute_topological_order(pairwise_counts: np.ndarray) -> List[int]:
    """Topological order from pairwise precedence P[a, b] (a completed before b)."""
    scores = []
    for v in range(NUM_TASKS):
        strict_preds = sum(1 for u in range(NUM_TASKS) if u != v and pairwise_counts[u, v] > pairwise_counts[v, u])
        net_after = int(pairwise_counts[:, v].sum() - pairwise_counts[v, :].sum())
        scores.append((strict_preds, net_after, ALL_TASKS[v], v))
    scores.sort()
    return [item[3] for item in scores]


def _extract_episode_events(obs: np.ndarray) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Return chronological (hit_t, task_idx) list (3-frame persistence) and initial_done mask."""
    sat = compute_obs_satisfaction(obs)
    init_done = sat[0].copy()
    events: List[Tuple[int, int]] = []
    for k_idx in range(NUM_TASKS):
        if init_done[k_idx]:
            continue
        hits = np.flatnonzero(sat[1:, k_idx]) + 1
        pers = [int(h) for h in hits if h + 2 < len(sat) and sat[h : h + 3, k_idx].all()]
        if pers:
            events.append((pers[0], k_idx))
    events.sort(key=lambda x: (x[0], x[1]))
    return events, init_done


def prepare_dataset(out_dir: Path = OUT_DIR, hdf5_path: Path = DATA_HDF5) -> Dict[str, Any]:
    """Parse D4RL/kitchen/mixed-v2, segment all 7 skills cleanly, and save arrays + DAG."""
    if not hdf5_path.is_file():
        raise FileNotFoundError(
            f"Missing {hdf5_path}. Download D4RL/kitchen/mixed-v2 using Minari and "
            "set MINARI_DATASETS_PATH to the directory containing D4RL."
        )
    verify_env_constants()
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    obs_parts: List[np.ndarray] = []
    act_parts: List[np.ndarray] = []
    ep_id_parts: List[np.ndarray] = []
    comp_parts: List[np.ndarray] = []
    next_comp_parts: List[np.ndarray] = []
    valid_parts: List[np.ndarray] = []
    nonempty_valid_parts: List[np.ndarray] = []

    ep_starts: List[int] = []
    ep_ends: List[int] = []
    ep_hit_times: List[np.ndarray] = []
    ep_seqs: List[List[int]] = []
    segments: List[List[int]] = []

    pairwise = np.zeros((NUM_TASKS, NUM_TASKS), dtype=np.int64)
    imm_edges = np.zeros((NUM_TASKS + 1, NUM_TASKS), dtype=np.int64)
    init_done_counts = Counter()

    offset = 0
    import h5py
    with h5py.File(hdf5_path, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        num_eps = len(ep_names)
        assert num_eps == 621, f"Expected 621 episodes, found {num_eps}"

        for ep_idx, name in enumerate(ep_names):
            grp = f[name]
            ep_obs = np.asarray(grp["observations"]["observation"][:], dtype=np.float32)
            ep_act = np.asarray(grp["actions"][:], dtype=np.float32)
            n = len(ep_act)
            assert len(ep_obs) == n + 1 and ep_obs.shape[1] == OBS_DIM and ep_act.shape[1] == ACTION_DIM
            assert np.isfinite(ep_obs).all() and np.isfinite(ep_act).all()

            events, init_done = _extract_episode_events(ep_obs)
            for k_idx in range(NUM_TASKS):
                if init_done[k_idx]:
                    init_done_counts[ALL_TASKS[k_idx]] += 1

            hit_arr = np.full((NUM_TASKS,), -1, dtype=np.int32)
            comp = np.zeros((n + 1, NUM_TASKS), dtype=np.float32)
            comp[:, init_done] = 1.0
            for h_t, k_idx in events:
                hit_arr[k_idx] = h_t
                comp[h_t:, k_idx] = 1.0

            seq = [k_idx for _, k_idx in events]
            ep_seqs.append(seq)
            for i in range(len(seq)):
                u = seq[i]
                if i == 0:
                    imm_edges[NUM_TASKS, u] += 1
                else:
                    imm_edges[seq[i - 1], u] += 1
                for j in range(i + 1, len(seq)):
                    pairwise[u, seq[j]] += 1

            # Clean 7-task segmentation stopping strictly at hit time h_t (actions [0..h_t-1] reach obs[h_t]).
            # Eliminates both cross-task contamination and post-hit transition action leakage.
            for pos, (h_t, k_idx) in enumerate(events):
                prev_t = 0 if pos == 0 else events[pos - 1][0]
                seg_start = max(prev_t, h_t - 140)
                seg_end = min(n, h_t)
                if seg_end - seg_start < 4:
                    continue
                before_mask = int(sum((1 << events[q][1]) for q in range(pos)))
                segments.append([
                    ep_idx,
                    offset + seg_start,
                    offset + seg_end,
                    k_idx,
                    before_mask,
                    h_t - seg_start,
                    offset + h_t,
                ])

            acts_pad = np.concatenate([ep_act, np.zeros((1, ACTION_DIM), dtype=np.float32)], axis=0)
            val = np.r_[np.ones(n, dtype=bool), False]
            # Exclude 1-step artifact episodes (n < 4) from norm stats & uncond training.
            nonempty_val = val if n >= 4 else np.zeros((n + 1,), dtype=bool)
            next_comp = np.concatenate([comp[1:], comp[-1:]], axis=0)

            ep_starts.append(offset)
            ep_ends.append(offset + n)
            ep_hit_times.append(hit_arr)
            obs_parts.append(ep_obs)
            act_parts.append(acts_pad)
            ep_id_parts.append(np.full((n + 1,), ep_idx, dtype=np.int32))
            comp_parts.append(comp)
            next_comp_parts.append(next_comp)
            valid_parts.append(val)
            nonempty_valid_parts.append(nonempty_val)
            offset += n + 1

    obs_all = np.concatenate(obs_parts, axis=0)
    act_all = np.concatenate(act_parts, axis=0)
    ep_id_all = np.concatenate(ep_id_parts, axis=0)
    comp_all = np.concatenate(comp_parts, axis=0)
    next_comp_all = np.concatenate(next_comp_parts, axis=0)
    valid_all = np.concatenate(valid_parts, axis=0)
    nonempty_valid_all = np.concatenate(nonempty_valid_parts, axis=0)
    seg_arr = np.asarray(segments, dtype=np.int64)
    ep_starts_arr = np.asarray(ep_starts, dtype=np.int64)
    ep_ends_arr = np.asarray(ep_ends, dtype=np.int64)
    ep_hit_arr = np.stack(ep_hit_times, axis=0)

    obs_mean = obs_all[nonempty_valid_all].mean(axis=0).astype(np.float32)
    obs_std = np.maximum(obs_all[nonempty_valid_all].std(axis=0), 0.05).astype(np.float32)

    topo_idx = compute_topological_order(pairwise)
    topo_names = [ALL_TASKS[i] for i in topo_idx]
    median_rel_hit_order = [
        ALL_TASKS[k_idx]
        for k_idx in sorted(
            range(NUM_TASKS),
            key=lambda k: float(np.median([
                ep_hit_arr[e, k] / float(ep_ends_arr[e] - ep_starts_arr[e])
                for e in range(len(ep_seqs))
                if ep_hit_arr[e, k] >= 0
            ])),
        )
    ]

    rng = np.random.default_rng(20261121)
    fold_exact = 0
    for _ in range(10):
        keep = rng.choice(len(ep_seqs), size=int(round(0.9 * len(ep_seqs))), replace=False)
        p_fold = np.zeros((NUM_TASKS, NUM_TASKS), dtype=np.int64)
        for e in keep:
            sq = ep_seqs[int(e)]
            for i in range(len(sq)):
                for j in range(i + 1, len(sq)):
                    p_fold[sq[i], sq[j]] += 1
        if compute_topological_order(p_fold) == topo_idx:
            fold_exact += 1

    seg_lens = seg_arr[:, 2] - seg_arr[:, 1]
    horizons: List[int] = []
    seg_counts: Dict[str, int] = {}
    seg_median_lens: Dict[str, float] = {}
    for k_idx, name in enumerate(ALL_TASKS):
        lens_k = seg_lens[seg_arr[:, 3] == k_idx]
        assert len(lens_k) > 0, f"No segments for {name}"
        h_k = int(np.clip(np.ceil(np.quantile(lens_k, 0.99) * 1.35), 80, 180))
        horizons.append(h_k)
        seg_counts[name] = int(len(lens_k))
        seg_median_lens[name] = float(np.median(lens_k))

    ep_seq_pad = np.full((len(ep_seqs), NUM_TASKS), -1, dtype=np.int32)
    ep_seq_hits = np.full((len(ep_seqs), NUM_TASKS), -1, dtype=np.int32)
    ep_seq_len = np.zeros((len(ep_seqs),), dtype=np.int32)
    for e_idx, sq in enumerate(ep_seqs):
        ep_seq_len[e_idx] = len(sq)
        for j, k_idx in enumerate(sq):
            ep_seq_pad[e_idx, j] = k_idx
            ep_seq_hits[e_idx, j] = ep_starts_arr[e_idx] + ep_hit_arr[e_idx, k_idx]

    gc_active_list: List[int] = []
    for e_idx, sq in enumerate(ep_seqs):
        if not sq:
            continue
        last_hit = int(ep_hit_arr[e_idx, sq[-1]])
        n_ep = int(ep_ends_arr[e_idx] - ep_starts_arr[e_idx])
        max_t = min(n_ep, last_hit)
        gc_active_list.extend(range(int(ep_starts_arr[e_idx]), int(ep_starts_arr[e_idx]) + max_t))
    gc_active_indices = np.asarray(gc_active_list, dtype=np.int64)
    uncond_valid_indices = np.flatnonzero(nonempty_valid_all).astype(np.int64)

    ep_sets = [set(sq) for sq in ep_seqs]
    supported_unseen: List[List[str]] = []
    unsupported_unseen: List[List[str]] = []
    for comb in combinations(range(NUM_TASKS), 4):
        s_comb = set(comb)
        if sum(1 for es in ep_sets if s_comb.issubset(es)) == 0:
            ordered = [ALL_TASKS[k] for k in topo_idx if k in comb]
            ok_init = int(imm_edges[NUM_TASKS, TASK_TO_IDX[ordered[0]]]) > 0
            if ok_init:
                supported_unseen.append(ordered)
            else:
                unsupported_unseen.append(ordered)
    off_ordered = [k for k in topo_names if k in OFFICIAL_TARGET_4]
    supported_unseen.sort(key=lambda x: (0 if x == off_ordered else 1, tuple(x)))

    np.savez(
        data_dir / "prepared_data.npz",
        observations=obs_all,
        actions=act_all,
        ep_ids=ep_id_all,
        completed_mask=comp_all,
        next_completed_mask=next_comp_all,
        valid=valid_all,
        segments=seg_arr,
        ep_starts=ep_starts_arr,
        ep_ends=ep_ends_arr,
        ep_hit_arr=ep_hit_arr,
        ep_seq_pad=ep_seq_pad,
        ep_seq_hits=ep_seq_hits,
        ep_seq_len=ep_seq_len,
        gc_active_indices=gc_active_indices,
        uncond_valid_indices=uncond_valid_indices,
        obs_mean=obs_mean,
        obs_std=obs_std,
        pairwise_counts=pairwise,
        imm_edges=imm_edges,
        topo_idx=np.asarray(topo_idx, dtype=np.int32),
        option_horizons=np.asarray(horizons, dtype=np.int32),
    )

    summary = {
        "dataset": "D4RL/kitchen/mixed-v2",
        "hdf5_sha256": sha256_file(hdf5_path),
        "episodes": len(ep_seqs),
        "valid_transitions": int(nonempty_valid_all.sum()),
        "gc_active_transitions": int(len(gc_active_indices)),
        "total_segments": int(len(seg_arr)),
        "segment_counts": seg_counts,
        "segment_median_lengths": seg_median_lens,
        "option_horizons": {ALL_TASKS[i]: horizons[i] for i in range(NUM_TASKS)},
        "topological_order": topo_names,
        "topological_order_indices": topo_idx,
        "median_rel_hit_order": median_rel_hit_order,
        "fold90_exact_recoveries": f"{fold_exact}/10",
        "pairwise_strict_inversions": int(sum(1 for i in range(NUM_TASKS) for j in range(i + 1, NUM_TASKS) if pairwise[i, j] > 0 and pairwise[j, i] > 0)),
        "init_done_counts": dict(init_done_counts),
        "official_target": list(OFFICIAL_TARGET_4),
        "supported_unseen_4task_combos": supported_unseen,
        "unsupported_unseen_4task_combos": unsupported_unseen,
        "pairwise_counts": pairwise.tolist(),
        "imm_edges_rows_tasks_then_init": imm_edges.tolist(),
    }
    save_json(data_dir / "data_summary.json", summary)
    return summary


# ------------------------- Diffusion Policy (Chi et al., RSS 2023) -------------------------


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=torch.float32) * -emb)
        emb = x.float()[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1).to(x.dtype)


class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels: int, out_channels: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
        ])
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
        )
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond).unsqueeze(-1)
        scale, bias = embed.chunk(2, dim=1)
        out = scale * out + bias
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim: int = ACTION_DIM,
        global_cond_dim: int = 125,
        diffusion_step_embed_dim: int = 128,
        down_dims: Tuple[int, ...] = (128, 256, 512),
        kernel_size: int = 5,
        n_groups: int = 8,
    ):
        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]

        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
        ])

        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size, n_groups),
                nn.Conv1d(dim_out, dim_out, 3, 2, 1) if not is_last else nn.Identity(),
            ]))

        self.up_modules = nn.ModuleList([])
        rev_dims = list(reversed(down_dims))
        up_out_dims = rev_dims[1:] + [start_dim]
        for ind, (skip_dim, dim_out) in enumerate(zip(rev_dims, up_out_dims)):
            is_last = ind >= (len(rev_dims) - 1)
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(skip_dim * 2, dim_out, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size, n_groups),
                nn.ConvTranspose1d(dim_out, dim_out, 4, 2, 1) if not is_last else nn.Identity(),
            ]))

        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        x = sample.permute(0, 2, 1)
        t_emb = self.diffusion_step_encoder(timestep.to(torch.float32)).to(x.dtype)
        cond = torch.cat([t_emb, global_cond], dim=-1)

        skips: List[torch.Tensor] = []
        for res1, res2, downsample in self.down_modules:
            x = res1(x, cond)
            x = res2(x, cond)
            skips.append(x)
            x = downsample(x)

        for mid in self.mid_modules:
            x = mid(x, cond)

        for res1, res2, upsample in self.up_modules:
            x = torch.cat([x, skips.pop()], dim=1)
            x = res1(x, cond)
            x = res2(x, cond)
            x = upsample(x)

        x = self.final_conv(x)
        return x.permute(0, 2, 1)


def make_cosine_schedule(num_steps: int = DIFF_STEPS, s: float = 0.008) -> Dict[str, torch.Tensor]:
    steps = torch.arange(num_steps + 1, dtype=torch.float64)
    t = steps / num_steps
    alphas_bar = torch.cos((t + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_bar = alphas_bar / alphas_bar[0]
    betas = 1.0 - (alphas_bar[1:] / alphas_bar[:-1])
    betas = torch.clamp(betas, min=1e-5, max=0.999)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]], dim=0)
    return {
        "betas": betas.float(),
        "alphas": alphas.float(),
        "alphas_cumprod": alphas_cumprod.float(),
        "alphas_cumprod_prev": alphas_cumprod_prev.float(),
        "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod).float(),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod).float(),
    }


@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    global_cond: torch.Tensor,
    schedule: Dict[str, torch.Tensor],
    num_inference_steps: int = DDIM_STEPS,
    noise: Optional[torch.Tensor] = None,
    step_noises: Optional[torch.Tensor] = None,
    eta: float = 0.0,
) -> torch.Tensor:
    """Deterministic DDIM (trailing linspace from T-1 to 0) or DDPM (eta=1.0, steps=T)."""
    assert 1 <= num_inference_steps <= DIFF_STEPS
    bsz = global_cond.shape[0]
    device = global_cond.device
    x = torch.randn((bsz, DIFF_T_P, ACTION_DIM), device=device, dtype=torch.float32) if noise is None else noise.to(device=device, dtype=torch.float32).clone()

    alphas_cumprod = schedule["alphas_cumprod"].to(device)
    if num_inference_steps == DIFF_STEPS:
        timesteps = list(range(DIFF_STEPS - 1, -1, -1))
    else:
        timesteps = torch.linspace(DIFF_STEPS - 1, 0, num_inference_steps).round().long().tolist()

    for s_idx, t_int in enumerate(timesteps):
        t_batch = torch.full((bsz,), t_int, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch, global_cond)

        alpha_t = alphas_cumprod[t_int]
        prev_t = timesteps[s_idx + 1] if (s_idx + 1 < len(timesteps)) else -1
        alpha_prev = alphas_cumprod[prev_t] if prev_t >= 0 else torch.ones_like(alpha_t)

        x0_pred = (x - torch.sqrt(1.0 - alpha_t) * eps_pred) / torch.sqrt(alpha_t)
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        sigma = 0.0
        if eta > 0.0 and prev_t >= 0:
            sigma = eta * torch.sqrt((1.0 - alpha_prev) / (1.0 - alpha_t)) * torch.sqrt(1.0 - alpha_t / alpha_prev)
        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)) * eps_pred
        x = torch.sqrt(alpha_prev) * x0_pred + dir_xt
        if eta > 0.0 and prev_t >= 0 and sigma > 0:
            z = step_noises[:, s_idx] if step_noises is not None else torch.randn_like(x)
            x = x + sigma * z
    return torch.clamp(x, -1.0, 1.0)


class EMA:
    def __init__(self, model: nn.Module, max_value: float = 0.995, power: float = 0.75):
        self.max_value = max_value
        self.power = power
        self.step = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._fp_params: List[torch.Tensor] = []
        self._fp_shadow: List[torch.Tensor] = []
        self._other_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self._fp_params.append(v.detach())
                self._fp_shadow.append(self.shadow[k])
            else:
                self._other_pairs.append((self.shadow[k], v.detach()))

    def update(self, model: Optional[nn.Module] = None) -> None:
        self.step += 1
        decay = max(0.0, min(self.max_value, 1.0 - (1.0 + self.step) ** (-self.power)))
        with torch.no_grad():
            if self._fp_shadow:
                torch._foreach_mul_(self._fp_shadow, decay)
                torch._foreach_add_(self._fp_shadow, self._fp_params, alpha=1.0 - decay)
            for s_t, p_t in self._other_pairs:
                s_t.copy_(p_t)


# ------------------------- MLP BC & GC-IQL Models -------------------------


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, n_layers: int = 3):
        super().__init__()
        layers: List[nn.Module] = []
        cur = in_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(cur, hidden), nn.LayerNorm(hidden), nn.GELU()])
            cur = hidden
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GCIQL(nn.Module):
    def __init__(self, cond_dim: int, chunk_len: int):
        super().__init__()
        act_flat = ACTION_DIM * chunk_len
        self.chunk_len = chunk_len
        self.q1 = MLPBlock(cond_dim + act_flat, 1)
        self.q2 = MLPBlock(cond_dim + act_flat, 1)
        self.q1_target = MLPBlock(cond_dim + act_flat, 1)
        self.q2_target = MLPBlock(cond_dim + act_flat, 1)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.v = MLPBlock(cond_dim, 1)
        self.actor = MLPBlock(cond_dim, act_flat)

    def predict_chunk(self, cond: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(cond)).view(cond.shape[0], self.chunk_len, ACTION_DIM)


class SkillMLPBC(nn.Module):
    def __init__(self, cond_dim: int = 125, chunk_len: int = DIFF_T_A):
        super().__init__()
        self.chunk_len = chunk_len
        self.net = MLPBlock(cond_dim, ACTION_DIM * chunk_len)

    def predict_chunk(self, cond: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(cond)).view(cond.shape[0], self.chunk_len, ACTION_DIM)


# ------------------------- GPU Tensor Dataset & Samplers -------------------------


class GPUTensorDataset:
    def __init__(self, npz_path: Path, device: torch.device):
        z = np.load(npz_path)
        self.obs_mean = torch.from_numpy(z["obs_mean"]).to(device=device, dtype=torch.float32)
        self.obs_std = torch.from_numpy(z["obs_std"]).to(device=device, dtype=torch.float32)
        self.norm_obs = (torch.from_numpy(z["observations"]).to(device=device, dtype=torch.float32) - self.obs_mean) / self.obs_std
        self.actions = torch.from_numpy(z["actions"]).to(device=device, dtype=torch.float32)
        self.ep_ids = torch.from_numpy(z["ep_ids"]).to(device=device, dtype=torch.long)
        self.comp = torch.from_numpy(z["completed_mask"]).to(device=device, dtype=torch.float32)
        self.next_comp = torch.from_numpy(z["next_completed_mask"]).to(device=device, dtype=torch.float32)
        self.ep_starts = torch.from_numpy(z["ep_starts"]).to(device=device, dtype=torch.long)
        self.ep_ends = torch.from_numpy(z["ep_ends"]).to(device=device, dtype=torch.long)
        self.ep_seq_pad = torch.from_numpy(z["ep_seq_pad"]).to(device=device, dtype=torch.long)
        self.ep_seq_hits = torch.from_numpy(z["ep_seq_hits"]).to(device=device, dtype=torch.long)
        self.ep_seq_len = torch.from_numpy(z["ep_seq_len"]).to(device=device, dtype=torch.long)
        self.gc_active = torch.from_numpy(z["gc_active_indices"]).to(device=device, dtype=torch.long)
        self.uncond_valid = torch.from_numpy(z["uncond_valid_indices"]).to(device=device, dtype=torch.long)

        seg = z["segments"]
        self.skill_banks: List[torch.Tensor] = []
        self.skill_counts: List[int] = []
        for k_idx in range(NUM_TASKS):
            sk = seg[seg[:, 3] == k_idx]
            t_sk = torch.from_numpy(sk).to(device=device, dtype=torch.long)
            self.skill_banks.append(t_sk)
            self.skill_counts.append(len(sk))
        max_n = max(self.skill_counts)
        self.seg_bank = torch.zeros((NUM_TASKS, max_n, seg.shape[1]), device=device, dtype=torch.long)
        for k_idx, t_sk in enumerate(self.skill_banks):
            self.seg_bank[k_idx, : len(t_sk)] = t_sk
        self.seg_lens = torch.tensor(self.skill_counts, device=device, dtype=torch.long)
        self.eye_tasks = torch.eye(NUM_TASKS, device=device, dtype=torch.float32)
        self.obj_obs_mask = torch.from_numpy(OBJ_OBS_MASK).to(device=device, dtype=torch.float32)
        self.device = device
        z.close()

    def _gather_obs_hist(self, idx: torch.Tensor, min_idx: torch.Tensor) -> torch.Tensor:
        prev_idx = torch.maximum(min_idx, idx - 1)
        return torch.cat([self.norm_obs[prev_idx], self.norm_obs[idx]], dim=-1)

    def _gather_action_chunk(self, idx: torch.Tensor, end_excl: torch.Tensor, chunk_len: int) -> torch.Tensor:
        offsets = torch.arange(chunk_len, device=self.device, dtype=torch.long)[None, :]
        q = idx[:, None] + offsets
        valid_mask = q < end_excl[:, None]
        q_safe = torch.minimum(q, (end_excl - 1)[:, None])
        acts = self.actions[q_safe]
        return torch.where(valid_mask.unsqueeze(-1), acts, torch.zeros_like(acts))

    def sample_uncond_batch(self, bsz: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        sel = torch.randint(0, len(self.uncond_valid), (bsz,), device=self.device, generator=gen)
        idx = self.uncond_valid[sel]
        ep = self.ep_ids[idx]
        obs_hist = self._gather_obs_hist(idx, self.ep_starts[ep])
        chunk = self._gather_action_chunk(idx, self.ep_ends[ep], DIFF_T_P)
        return obs_hist, chunk

    def sample_skill_batch(
        self, bsz: int, gen: torch.Generator, chunk_len: int = DIFF_T_P, factored: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k = torch.randint(0, NUM_TASKS, (bsz,), device=self.device, generator=gen)
        u_seg = torch.rand((bsz,), device=self.device, generator=gen)
        j = torch.minimum((u_seg * self.seg_lens[k].float()).long(), self.seg_lens[k] - 1)
        sg = self.seg_bank[k, j]
        seg_start = sg[:, 1]
        seg_end = sg[:, 2]
        u_step = torch.rand((bsz,), device=self.device, generator=gen)
        idx = seg_start + torch.minimum((u_step * (seg_end - seg_start).float()).long(), seg_end - seg_start - 1)
        if factored:
            prev_idx = torch.maximum(seg_start, idx - 1)
            mask = self.obj_obs_mask[k]
            obs_hist = torch.cat([self.norm_obs[prev_idx] * mask, self.norm_obs[idx] * mask], dim=-1)
        else:
            obs_hist = self._gather_obs_hist(idx, seg_start)
        cond = torch.cat([obs_hist, self.eye_tasks[k]], dim=-1)
        chunk = self._gather_action_chunk(idx, seg_end, chunk_len)
        return cond, chunk

    def sample_gc_batch(self, bsz: int, gen: torch.Generator, chunk_len: int = DIFF_T_P, return_rl: bool = False):
        """HER-relabeling sampler across ALL 7 tasks with chronological future prefixes."""
        sel = torch.randint(0, len(self.gc_active), (bsz,), device=self.device, generator=gen)
        idx = self.gc_active[sel]
        ep = self.ep_ids[idx]
        ep_start = self.ep_starts[ep]
        ep_end = self.ep_ends[ep]

        c_t = self.comp[idx]
        hits_e = self.ep_seq_hits[ep]
        seqs_e = self.ep_seq_pad[ep]

        is_future = hits_e > idx[:, None]
        num_future = is_future.sum(dim=1)
        n_ep_len = self.ep_seq_len[ep]
        start_fut_col = n_ep_len - num_future

        use_full = torch.rand((bsz,), device=self.device, generator=gen) < 0.6
        rand_m = 1 + torch.minimum(
            (torch.rand((bsz,), device=self.device, generator=gen) * num_future.float()).long(),
            num_future - 1,
        )
        m = torch.where(use_full, num_future, rand_m)
        end_fut_col = start_fut_col + m

        cols = torch.arange(NUM_TASKS, device=self.device, dtype=torch.long)[None, :]
        in_desired_pos = (cols < end_fut_col[:, None]) & (seqs_e >= 0)
        desired = torch.zeros((bsz, NUM_TASKS), device=self.device, dtype=torch.float32)
        desired.scatter_add_(1, torch.clamp(seqs_e, min=0), in_desired_pos.float())

        last_col = end_fut_col - 1
        last_hit_global = hits_e.gather(1, last_col[:, None]).squeeze(1)
        # Strictly stop chunk at last_hit_global so post-goal actions toward subsequent skills never leak.
        goal_end_excl = last_hit_global

        rem_t = desired * (1.0 - c_t)
        obs_hist = self._gather_obs_hist(idx, ep_start)
        cond_t = torch.cat([obs_hist, c_t, desired, rem_t], dim=-1)
        chunk = self._gather_action_chunk(idx, goal_end_excl, chunk_len)

        if not return_rl:
            return cond_t, chunk

        k_steps = torch.minimum(torch.full_like(idx, chunk_len), torch.clamp(last_hit_global - idx, min=1))
        next_idx = idx + k_steps
        next_hist = self._gather_obs_hist(next_idx, ep_start)
        c_next = self.comp[next_idx]
        rem_next = desired * (1.0 - c_next)
        cond_next = torch.cat([next_hist, c_next, desired, rem_next], dim=-1)

        gammas = (0.99 ** torch.arange(chunk_len, device=self.device, dtype=torch.float32))[None, :]
        step_offsets = torch.arange(chunk_len, device=self.device, dtype=torch.long)[None, :]
        valid_j = step_offsets < k_steps[:, None]
        q_j = torch.minimum(idx[:, None] + step_offsets, ep_end[:, None] - 1)
        delta_comp = self.next_comp[q_j] - self.comp[q_j]
        step_rew = (delta_comp * desired[:, None, :]).sum(dim=-1) * valid_j.float()
        rew = (step_rew * gammas).sum(dim=-1, keepdim=True)
        done = (rem_next.sum(dim=-1, keepdim=True) < 0.5).float()
        discount = (0.99 ** k_steps.float()).unsqueeze(-1) * (1.0 - done)
        return cond_t, chunk, rew, cond_next, discount


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _model_meta_path(ckpt_path: Path) -> Path:
    return ckpt_path.with_suffix(".json")


def train_model(
    method: str,
    seed: int,
    updates: int = 100000,
    batch_size: int = 256,
    out_dir: Path = OUT_DIR,
    use_bf16: bool = True,
    use_cudagraph: bool = True,
    down_dims: Tuple[int, ...] = (128, 256, 512),
    allow_tf32: bool = True,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = GPUTensorDataset(out_dir / "data/prepared_data.npz", device=device)
    ckpt_dir = out_dir / "models" / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{method}.pt"
    log_path = ckpt_dir / f"{method}_train.jsonl"

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1009 + 17)
    t0 = time.monotonic()

    if method in DIFFUSION_METHODS:
        cond_dim = {
            "uncond_diffusion": 2 * OBS_DIM,
            "gc_diffusion": 2 * OBS_DIM + 3 * NUM_TASKS,
            "ours_skill_diffusion": 2 * OBS_DIM + NUM_TASKS,
            "ours_factored_diffusion": 2 * OBS_DIM + NUM_TASKS,
        }[method]
        factored = (method == "ours_factored_diffusion")
        model = ConditionalUnet1D(input_dim=ACTION_DIM, global_cond_dim=cond_dim, down_dims=down_dims).to(device)
        schedule = make_cosine_schedule(DIFF_STEPS)
        sq_a = schedule["sqrt_alphas_cumprod"].to(device)
        sq_1ma = schedule["sqrt_one_minus_alphas_cumprod"].to(device)

        warmup_steps = 500
        base_lr = 1e-4

        def lr_lambda(step0: int) -> float:
            if step0 < warmup_steps:
                return float(step0 + 1) / float(max(1, warmup_steps))
            prog = float(step0 - warmup_steps) / float(max(1, updates - warmup_steps))
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        lr_sched_cpu = np.array([base_lr * lr_lambda(s0) for s0 in range(updates)], dtype=np.float32)
        lr_sched_gpu = torch.from_numpy(lr_sched_cpu).to(device=device, dtype=torch.float32)
        lr_tensor = torch.tensor(float(lr_sched_cpu[0]), device=device, dtype=torch.float32)

        fused_ok = (device.type == "cuda")
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr_tensor,
            weight_decay=1e-6,
            betas=(0.95, 0.999),
            fused=fused_ok,
            capturable=fused_ok,
        )
        ema = EMA(model)
        amp_enabled = use_bf16 and device.type == "cuda"
        graph_mode = (device.type == "cuda") and use_cudagraph

        if graph_mode:
            static_noisy = torch.zeros((batch_size, DIFF_T_P, ACTION_DIM), device=device, dtype=torch.float32)
            static_t = torch.zeros((batch_size,), device=device, dtype=torch.long)
            static_cond = torch.zeros((batch_size, cond_dim), device=device, dtype=torch.float32)
            static_noise = torch.zeros((batch_size, DIFF_T_P, ACTION_DIM), device=device, dtype=torch.float32)
            w_init = {k: v.detach().clone() for k, v in model.state_dict().items()}

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    opt.zero_grad(set_to_none=False)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        pred_w = model(static_noisy, static_t, static_cond)
                        loss_w = F.mse_loss(pred_w.float(), static_noise)
                    loss_w.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                    opt.step()
            torch.cuda.current_stream().wait_stream(s)

            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(w_init[k])
                del w_init
                opt.zero_grad(set_to_none=False)
                for p in model.parameters():
                    for sv in opt.state[p].values():
                        if isinstance(sv, torch.Tensor):
                            sv.zero_()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    static_pred = model(static_noisy, static_t, static_cond)
                    static_loss = F.mse_loss(static_pred.float(), static_noise)
                static_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                opt.step()

        log_rows: List[str] = []
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for step in range(1, updates + 1):
            if method == "uncond_diffusion":
                cond, clean_chunk = ds.sample_uncond_batch(batch_size, gen)
            elif method == "gc_diffusion":
                cond, clean_chunk = ds.sample_gc_batch(batch_size, gen, DIFF_T_P, return_rl=False)
            else:
                cond, clean_chunk = ds.sample_skill_batch(batch_size, gen, DIFF_T_P, factored=factored)

            noise = torch.randn(clean_chunk.shape, device=device, dtype=torch.float32, generator=gen)
            t = torch.randint(0, DIFF_STEPS, (batch_size,), device=device, generator=gen)
            noisy = sq_a[t][:, None, None] * clean_chunk + sq_1ma[t][:, None, None] * noise

            lr_tensor.copy_(lr_sched_gpu[step - 1])
            if graph_mode:
                static_noisy.copy_(noisy)
                static_t.copy_(t)
                static_cond.copy_(cond)
                static_noise.copy_(noise)
                g.replay()
                loss_accum.add_(static_loss.detach())
            else:
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    pred = model(noisy, t, cond)
                    loss = F.mse_loss(pred.float(), noise)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                opt.step()
                loss_accum.add_(loss.detach())

            ema.update()

            if step % 2000 == 0 or step == updates:
                n_win = 2000 if step % 2000 == 0 else (step % 2000)
                avg_l = float((loss_accum / float(n_win)).item())
                loss_accum.zero_()
                row = {"step": step, "loss": avg_l, "lr": float(lr_sched_cpu[step - 1]), "sec": round(time.monotonic() - t0, 2)}
                assert math.isfinite(row["loss"]), f"NaN loss at step {step}"
                log_rows.append(json.dumps(row))
                if step % 10000 == 0 or step == updates:
                    print(f"[{method} seed={seed}] {row}", flush=True)

            if method == "ours_factored_diffusion" and seed == 2501 and step == 50000 and updates >= 100000:
                ckpt50 = ckpt_dir / "ours_factored_diffusion_50k.pt"
                sh50 = {k: v.detach().cpu() for k, v in ema.shadow.items()}
                torch.save({
                    "method": method,
                    "seed": seed,
                    "updates": 50000,
                    "cond_dim": cond_dim,
                    "down_dims": list(down_dims),
                    "model_state": sh50,
                    "param_count": count_parameters(model),
                }, ckpt50)
                save_json(_model_meta_path(ckpt50), {
                    "method": "ours_factored_diffusion_50k",
                    "seed": seed,
                    "updates": 50000,
                    "batch_size": batch_size,
                    "cond_dim": cond_dim,
                    "down_dims": list(down_dims),
                    "param_count": count_parameters(model),
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "sha256": sha256_file(ckpt50),
                })

        log_path.write_text("\n".join(log_rows) + "\n")
        cpu_shadow = {k: v.detach().cpu() for k, v in ema.shadow.items()}
        torch.save({
            "method": method,
            "seed": seed,
            "updates": updates,
            "cond_dim": cond_dim,
            "down_dims": list(down_dims),
            "model_state": cpu_shadow,
            "param_count": count_parameters(model),
        }, ckpt_path)
        meta = {
            "method": method,
            "seed": seed,
            "updates": updates,
            "batch_size": batch_size,
            "cond_dim": cond_dim,
            "down_dims": list(down_dims),
            "param_count": count_parameters(model),
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "bf16_amp": amp_enabled,
            "cudagraph": graph_mode,
            "final_loss": json.loads(log_rows[-1])["loss"],
            "all_finite": all(torch.isfinite(v).all().item() for v in cpu_shadow.values()),
            "sha256": sha256_file(ckpt_path),
        }
        assert meta["all_finite"]
        save_json(_model_meta_path(ckpt_path), meta)
        return ckpt_path

    if method in ("gc_iql_c1", "gc_iql_c8"):
        chunk_len = 1 if method == "gc_iql_c1" else 8
        cond_dim = 2 * OBS_DIM + 3 * NUM_TASKS
        model = GCIQL(cond_dim, chunk_len).to(device)
        fused_ok = (device.type == "cuda")
        q_opt = torch.optim.Adam(list(model.q1.parameters()) + list(model.q2.parameters()), lr=3e-4, fused=fused_ok)
        v_opt = torch.optim.Adam(model.v.parameters(), lr=3e-4, fused=fused_ok)
        a_opt = torch.optim.Adam(model.actor.parameters(), lr=3e-4, fused=fused_ok)
        a_sched = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=updates, eta_min=1e-6)

        expectile_tau = 0.7
        awr_temp = 3.0
        log_rows = []
        acc_q = torch.zeros((), device=device, dtype=torch.float32)
        acc_v = torch.zeros((), device=device, dtype=torch.float32)
        acc_a = torch.zeros((), device=device, dtype=torch.float32)
        q_params = list(model.q1.parameters()) + list(model.q2.parameters())
        qt_params = list(model.q1_target.parameters()) + list(model.q2_target.parameters())
        for step in range(1, updates + 1):
            cond_t, chunk, rew, cond_next, disc = ds.sample_gc_batch(batch_size, gen, chunk_len, return_rl=True)
            act_flat = chunk.reshape(batch_size, -1)

            with torch.no_grad():
                v_next = model.v(cond_next)
                q_target = rew + disc * v_next
                tq1 = model.q1_target(torch.cat([cond_t, act_flat], dim=-1))
                tq2 = model.q2_target(torch.cat([cond_t, act_flat], dim=-1))
                min_q = torch.minimum(tq1, tq2)

            v_pred = model.v(cond_t)
            adv = min_q - v_pred
            w_exp = torch.where(adv >= 0.0, expectile_tau, 1.0 - expectile_tau)
            v_loss = (w_exp * (adv ** 2)).mean()
            v_opt.zero_grad(set_to_none=True)
            v_loss.backward()
            v_opt.step()

            inp_q = torch.cat([cond_t, act_flat], dim=-1)
            q_loss = F.mse_loss(model.q1(inp_q), q_target) + F.mse_loss(model.q2(inp_q), q_target)
            q_opt.zero_grad(set_to_none=True)
            q_loss.backward()
            q_opt.step()

            with torch.no_grad():
                torch._foreach_mul_(qt_params, 0.995)
                torch._foreach_add_(qt_params, q_params, alpha=0.005)
                v_cur = model.v(cond_t)
                q_cur = torch.minimum(model.q1_target(inp_q), model.q2_target(inp_q))
                awr_w = torch.clamp(torch.exp((q_cur - v_cur) * awr_temp), max=100.0)

            pred_flat = torch.tanh(model.actor(cond_t))
            a_loss = (awr_w * ((pred_flat - act_flat) ** 2).mean(dim=-1, keepdim=True)).mean()
            a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            a_opt.step()
            a_sched.step()

            acc_q.add_(q_loss.detach())
            acc_v.add_(v_loss.detach())
            acc_a.add_(a_loss.detach())
            if step % 2000 == 0 or step == updates:
                n_log = float(2000 if step % 2000 == 0 else (step % 2000))
                row = {
                    "step": step,
                    "q_loss": float((acc_q / n_log).item()),
                    "v_loss": float((acc_v / n_log).item()),
                    "a_loss": float((acc_a / n_log).item()),
                    "sec": round(time.monotonic() - t0, 2),
                }
                acc_q.zero_()
                acc_v.zero_()
                acc_a.zero_()
                assert math.isfinite(row["q_loss"]) and math.isfinite(row["v_loss"]) and math.isfinite(row["a_loss"])
                log_rows.append(json.dumps(row))
                if step % 10000 == 0 or step == updates:
                    print(f"[{method} seed={seed}] {row}", flush=True)

        log_path.write_text("\n".join(log_rows) + "\n")
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"method": method, "seed": seed, "updates": updates, "chunk_len": chunk_len, "cond_dim": cond_dim, "model_state": state, "param_count": count_parameters(model)}, ckpt_path)
        meta = {
            "method": method, "seed": seed, "updates": updates, "batch_size": batch_size,
            "chunk_len": chunk_len, "cond_dim": cond_dim, "param_count": count_parameters(model),
            "actor_param_count": count_parameters(model.actor),
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "final": json.loads(log_rows[-1]),
            "all_finite": all(torch.isfinite(v).all().item() for v in state.values()),
            "sha256": sha256_file(ckpt_path),
        }
        save_json(_model_meta_path(ckpt_path), meta)
        return ckpt_path

    if method in MLP_METHODS:
        is_gc_mlp = (method == "gc_mlp_bc")
        factored = (method == "ours_factored_mlp_bc")
        cond_dim = (2 * OBS_DIM + 3 * NUM_TASKS) if is_gc_mlp else (2 * OBS_DIM + NUM_TASKS)
        model = SkillMLPBC(cond_dim, chunk_len=DIFF_T_A).to(device)
        fused_ok = (device.type == "cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-6, fused=fused_ok)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=1e-6)
        log_rows = []
        acc_l = torch.zeros((), device=device, dtype=torch.float32)
        for step in range(1, updates + 1):
            if is_gc_mlp:
                cond, chunk = ds.sample_gc_batch(batch_size, gen, DIFF_T_A, return_rl=False)
            else:
                cond, chunk = ds.sample_skill_batch(batch_size, gen, DIFF_T_A, factored=factored)
            pred = model.predict_chunk(cond)
            loss = F.mse_loss(pred, chunk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            opt.step()
            sched.step()
            acc_l.add_(loss.detach())
            if step % 2000 == 0 or step == updates:
                n_log = float(2000 if step % 2000 == 0 else (step % 2000))
                row = {"step": step, "loss": float((acc_l / n_log).item()), "sec": round(time.monotonic() - t0, 2)}
                acc_l.zero_()
                assert math.isfinite(row["loss"])
                log_rows.append(json.dumps(row))
                if step % 10000 == 0 or step == updates:
                    print(f"[{method} seed={seed}] {row}", flush=True)
        log_path.write_text("\n".join(log_rows) + "\n")
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"method": method, "seed": seed, "updates": updates, "chunk_len": DIFF_T_A, "cond_dim": cond_dim, "model_state": state, "param_count": count_parameters(model)}, ckpt_path)
        meta = {
            "method": method, "seed": seed, "updates": updates, "batch_size": batch_size,
            "chunk_len": DIFF_T_A, "cond_dim": cond_dim, "param_count": count_parameters(model),
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "final_loss": json.loads(log_rows[-1])["loss"],
            "all_finite": all(torch.isfinite(v).all().item() for v in state.values()),
            "sha256": sha256_file(ckpt_path),
        }
        save_json(_model_meta_path(ckpt_path), meta)
        return ckpt_path

    raise ValueError(f"Unknown method: {method}")


# ------------------------- Batched MuJoCo Worker Pool -------------------------


def _kitchen_worker_loop(conn: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    envs: Dict[Tuple[str, ...], Any] = {}
    cur_env = None

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                break
            if cmd == "reset":
                tasks = tuple(msg[1])
                seed = int(msg[2])
                if tasks not in envs:
                    envs[tasks] = gym.make(
                        "FrankaKitchen-v1",
                        tasks_to_complete=list(tasks),
                        max_episode_steps=NATIVE_HORIZON,
                        remove_task_when_completed=False,
                        terminate_on_tasks_completed=False,
                    )
                cur_env = envs[tasks]
                o, info = cur_env.reset(seed=seed)
                conn.send(("ok", np.asarray(o["observation"], dtype=np.float32), list(info.get("episode_task_completions", []))))
            elif cmd == "step":
                act = np.asarray(msg[1], dtype=np.float64)
                o, _, term, trunc, info = cur_env.step(act)
                conn.send((
                    "ok",
                    np.asarray(o["observation"], dtype=np.float32),
                    list(info.get("episode_task_completions", [])),
                    bool(term or trunc),
                ))
    except Exception:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
    finally:
        for e in envs.values():
            try:
                e.close()
            except Exception:
                pass
        conn.close()


class KitchenWorkerPool:
    def __init__(self, num_workers: int):
        self.num_workers = int(num_workers)
        ctx = mp.get_context("spawn")
        self.conns: List[Any] = []
        self.procs: List[Any] = []
        for _ in range(self.num_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_kitchen_worker_loop, args=(child_conn,), daemon=True)
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def _recv_ok(self, slot: int) -> Tuple[Any, ...]:
        res = self.conns[slot].recv()
        if res[0] == "err":
            raise RuntimeError(f"Kitchen worker {slot} failed:\n{res[1]}")
        return res[1:]

    def reset_batch(self, active_slots: Sequence[int], tasks_list: Sequence[Tuple[str, ...]], seeds: Sequence[int]) -> List[Tuple[np.ndarray, List[str]]]:
        for slot, tasks, seed in zip(active_slots, tasks_list, seeds):
            self.conns[slot].send(("reset", list(tasks), int(seed)))
        return [self._recv_ok(slot) for slot in active_slots]  # type: ignore[misc]

    def step_batch(self, active_slots: Sequence[int], actions: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, List[str], bool]]:
        for slot, act in zip(active_slots, actions):
            self.conns[slot].send(("step", act))
        return [self._recv_ok(slot) for slot in active_slots]  # type: ignore[misc]

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


# ------------------------- Closed-Loop Controllers -------------------------


class LoadedController:
    def __init__(
        self,
        controller_name: str,
        ckpt_path: Path,
        data_summary: Dict[str, Any],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        device: torch.device,
        num_inference_steps: int = DDIM_STEPS,
    ):
        self.name = controller_name
        self.ckpt_sha256 = sha256_file(ckpt_path)
        self.device = device
        if device.type == "cuda":
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.obs_mean = obs_mean.astype(np.float32)
        self.obs_std = obs_std.astype(np.float32)
        self.horizons = [int(data_summary["option_horizons"][k]) for k in ALL_TASKS]
        self.topo_names = list(data_summary["topological_order"])
        self.topo_indices = [TASK_TO_IDX[n] for n in self.topo_names]
        self.wrong_indices = [TASK_TO_IDX[n] for n in data_summary["median_rel_hit_order"]]
        self.rev_indices = list(reversed(self.topo_indices))
        self.num_inference_steps = int(num_inference_steps)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.method = ckpt["method"]
        self.factored = self.method in ("ours_factored_diffusion", "ours_factored_mlp_bc")
        if self.method in DIFFUSION_METHODS:
            self.kind = "diffusion"
            down_dims = tuple(ckpt.get("down_dims", (128, 256, 512)))
            self.model = ConditionalUnet1D(input_dim=ACTION_DIM, global_cond_dim=ckpt["cond_dim"], down_dims=down_dims).to(device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.schedule = make_cosine_schedule(DIFF_STEPS)
            self.exec_len = DIFF_T_A
        elif self.method in ("gc_iql_c1", "gc_iql_c8"):
            self.kind = "iql"
            self.model = GCIQL(ckpt["cond_dim"], ckpt["chunk_len"]).to(device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.exec_len = int(ckpt["chunk_len"])
        elif self.method in MLP_METHODS:
            self.kind = "mlp_bc"
            self.model = SkillMLPBC(ckpt["cond_dim"], ckpt["chunk_len"]).to(device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.exec_len = int(ckpt["chunk_len"])
        else:
            raise ValueError(f"Unknown ckpt method: {self.method}")

    def norm_obs(self, obs: np.ndarray) -> np.ndarray:
        return ((obs - self.obs_mean) / self.obs_std).astype(np.float32)

    @torch.no_grad()
    def infer_batch(self, cond_batch: np.ndarray, episode_seeds: Sequence[int], chunk_indices: Sequence[int]) -> np.ndarray:
        cond_t = torch.from_numpy(cond_batch).to(device=self.device, dtype=torch.float32)
        if self.kind == "diffusion":
            eta = 1.0 if self.num_inference_steps == DIFF_STEPS else 0.0
            noises = []
            step_noises_list = []
            for es, ci in zip(episode_seeds, chunk_indices):
                rng = np.random.default_rng([int(es) + 1000003, int(ci) + 7919, 42])
                noises.append(rng.standard_normal((DIFF_T_P, ACTION_DIM)).astype(np.float32))
                if eta > 0.0:
                    step_noises_list.append(rng.standard_normal((self.num_inference_steps, DIFF_T_P, ACTION_DIM)).astype(np.float32))
            noise_t = torch.from_numpy(np.stack(noises, axis=0)).to(device=self.device, dtype=torch.float32)
            step_noises_t = (
                torch.from_numpy(np.stack(step_noises_list, axis=0)).to(device=self.device, dtype=torch.float32)
                if eta > 0.0 else None
            )
            out = ddim_sample(self.model, cond_t, self.schedule, self.num_inference_steps, noise=noise_t, step_noises=step_noises_t, eta=eta)
            return out[:, : self.exec_len, :].cpu().numpy()
        out = self.model.predict_chunk(cond_t)
        return out.cpu().numpy()


def evaluate_specs(
    pool: KitchenWorkerPool,
    ctrl: LoadedController,
    specs: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run all episode specs concurrently across pool workers with batched GPU inference."""
    n_specs = len(specs)
    results: List[Optional[Dict[str, Any]]] = [None] * n_specs
    idx_cursor = 0
    batch_slots: Dict[int, Dict[str, Any]] = {}

    def _init_slot(spec_idx: int, obs0: np.ndarray, done0: List[str]) -> Dict[str, Any]:
        sp = specs[spec_idx]
        target_tasks = tuple(sp["target_tasks"])
        target_mask = np.zeros((NUM_TASKS,), dtype=np.float32)
        for tname in target_tasks:
            target_mask[TASK_TO_IDX[tname]] = 1.0
        comp_set = set(done0)
        comp_vec = np.zeros((NUM_TASKS,), dtype=np.float32)
        for c in comp_set:
            comp_vec[TASK_TO_IDX[c]] = 1.0

        if "desired_order_idx" in sp:
            order_idx = list(sp["desired_order_idx"])
        elif ctrl.name in ("ours_wrong_order", "ours_factored_wrong_order", "ours_factored_mlp_wrong_order"):
            order_idx = [k for k in ctrl.wrong_indices if ALL_TASKS[k] in target_tasks]
        elif ctrl.name in ("ours_reversed_order", "ours_factored_reversed_order", "ours_factored_mlp_reversed_order"):
            order_idx = [k for k in ctrl.rev_indices if ALL_TASKS[k] in target_tasks]
        else:
            order_idx = [k for k in ctrl.topo_indices if ALL_TASKS[k] in target_tasks]

        obs_norm = ctrl.norm_obs(obs0)
        return {
            "spec_idx": spec_idx,
            "spec": sp,
            "target_tasks": target_tasks,
            "target_mask": target_mask,
            "order_idx": order_idx,
            "prev_obs_norm": obs_norm.copy(),
            "cur_obs_norm": obs_norm.copy(),
            "cur_obs_raw": obs0.copy(),
            "comp_set": comp_set,
            "comp_vec": comp_vec,
            "steps": 0,
            "chunk": None,
            "chunk_ptr": 0,
            "chunk_idx": 0,
            "cur_skill": None,
            "skill_steps": 0,
            "attempts": Counter(),
            "first_hits": {},
            "probe_prereq_done": False,
            "probe_target_steps": 0,
            "probe_target_ok": False,
            "probe_incidental": False,
        }

    while idx_cursor < n_specs or batch_slots:
        free_slots = [s for s in range(pool.num_workers) if s not in batch_slots]
        to_assign = min(len(free_slots), n_specs - idx_cursor)
        if to_assign > 0:
            slots = free_slots[:to_assign]
            spec_idxs = list(range(idx_cursor, idx_cursor + to_assign))
            idx_cursor += to_assign
            resets = pool.reset_batch(
                slots,
                [tuple(specs[si]["tasks_to_complete"]) for si in spec_idxs],
                [int(specs[si]["reset_seed"]) for si in spec_idxs],
            )
            for s, si, (o0, d0) in zip(slots, spec_idxs, resets):
                st = _init_slot(si, o0, d0)
                if st["spec"].get("stop_on_all_targets", True) and all(t in st["comp_set"] for t in st["target_tasks"]):
                    results[si] = _finalize_episode(st)
                else:
                    batch_slots[s] = st
            continue

        need_slots: List[int] = []
        need_conds: List[np.ndarray] = []
        need_seeds: List[int] = []
        need_cidx: List[int] = []

        for s in sorted(batch_slots.keys()):
            st = batch_slots[s]
            if ctrl.method in SKILL_METHODS:
                if st["cur_skill"] is None:
                    if st["spec"].get("probe_mode", False):
                        prereqs = [TASK_TO_IDX[x] for x in st["spec"]["prereqs"]]
                        tgt = TASK_TO_IDX[st["spec"]["probe_skill"]]
                        next_k = None
                        for pk in prereqs:
                            if ALL_TASKS[pk] not in st["comp_set"] and st["attempts"][pk] == 0:
                                next_k = pk
                                break
                        if next_k is None:
                            if all(ALL_TASKS[pk] in st["comp_set"] for pk in prereqs):
                                st["probe_prereq_done"] = True
                                if ALL_TASKS[tgt] in st["comp_set"]:
                                    st["probe_target_ok"] = True
                                    st["probe_incidental"] = True
                                elif st["attempts"][tgt] == 0:
                                    next_k = tgt
                    else:
                        avail = [k for k in st["order_idx"] if ALL_TASKS[k] not in st["comp_set"]]
                        next_k = min(avail, key=lambda k: (st["attempts"][k], st["order_idx"].index(k))) if avail else None
                    if next_k is None:
                        results[st["spec_idx"]] = _finalize_episode(st)
                        del batch_slots[s]
                        continue
                    st["cur_skill"] = next_k
                    st["skill_steps"] = 0
                    st["chunk"] = None
                    st["chunk_ptr"] = 0
                    st["prev_obs_norm"] = st["cur_obs_norm"].copy()

            if st["chunk"] is None or st["chunk_ptr"] >= len(st["chunk"]):
                if ctrl.method == "uncond_diffusion":
                    cond = np.concatenate([st["prev_obs_norm"], st["cur_obs_norm"]], axis=0)
                elif ctrl.method in GC_METHODS:
                    obs_hist = np.concatenate([st["prev_obs_norm"], st["cur_obs_norm"]], axis=0)
                    rem = st["target_mask"] * (1.0 - st["comp_vec"])
                    cond = np.concatenate([obs_hist, st["comp_vec"], st["target_mask"], rem], axis=0)
                else:
                    if ctrl.factored:
                        m_sk = OBJ_OBS_MASK[st["cur_skill"]]
                        obs_hist = np.concatenate([st["prev_obs_norm"] * m_sk, st["cur_obs_norm"] * m_sk], axis=0)
                    else:
                        obs_hist = np.concatenate([st["prev_obs_norm"], st["cur_obs_norm"]], axis=0)
                    sk_oh = np.zeros((NUM_TASKS,), dtype=np.float32)
                    sk_oh[st["cur_skill"]] = 1.0
                    cond = np.concatenate([obs_hist, sk_oh], axis=0)
                need_slots.append(s)
                need_conds.append(cond)
                need_seeds.append(int(st["spec"]["reset_seed"]))
                need_cidx.append(st["chunk_idx"])

        if need_slots:
            chunks = ctrl.infer_batch(np.stack(need_conds, axis=0), need_seeds, need_cidx)
            for s, ch in zip(need_slots, chunks):
                st = batch_slots[s]
                st["chunk"] = ch
                st["chunk_ptr"] = 0
                st["chunk_idx"] += 1

        if not batch_slots:
            continue

        step_slots = sorted(batch_slots.keys())
        step_actions = []
        for s in step_slots:
            st = batch_slots[s]
            a = np.clip(st["chunk"][st["chunk_ptr"]], -1.0, 1.0)
            st["chunk_ptr"] += 1
            step_actions.append(a)

        step_res = pool.step_batch(step_slots, step_actions)
        for s, (o_next, ep_done_list, env_done) in zip(step_slots, step_res):
            st = batch_slots[s]
            st["steps"] += 1
            st["skill_steps"] += 1
            st["prev_obs_norm"] = st["cur_obs_norm"]
            st["cur_obs_norm"] = ctrl.norm_obs(o_next)
            st["cur_obs_raw"] = o_next

            new_hits = [t for t in ep_done_list if t not in st["comp_set"]]
            for t in new_hits:
                st["comp_set"].add(t)
                st["comp_vec"][TASK_TO_IDX[t]] = 1.0
                st["first_hits"][t] = st["steps"]

            if ctrl.method in SKILL_METHODS:
                k = st["cur_skill"]
                k_name = ALL_TASKS[k]
                k_done = k_name in st["comp_set"]
                if st["spec"].get("probe_mode", False) and k_name == st["spec"]["probe_skill"]:
                    st["probe_target_steps"] = st["skill_steps"]
                    if k_done:
                        st["probe_target_ok"] = True
                if k_done or st["skill_steps"] >= ctrl.horizons[k]:
                    st["attempts"][k] += 1
                    st["cur_skill"] = None
                    st["chunk"] = None
                    st["chunk_ptr"] = 0
            elif ctrl.method in ("gc_diffusion", "gc_iql_c8", "gc_mlp_bc") and new_hits:
                st["chunk"] = None
                st["chunk_ptr"] = 0

            all_tgt_done = st["spec"].get("stop_on_all_targets", True) and all(
                t in st["comp_set"] for t in st["target_tasks"]
            )
            probe_done = False
            if st["spec"].get("probe_mode", False) and st["cur_skill"] is None:
                prereqs = [TASK_TO_IDX[x] for x in st["spec"]["prereqs"]]
                tgt = TASK_TO_IDX[st["spec"]["probe_skill"]]
                prereq_failed = any(ALL_TASKS[pk] not in st["comp_set"] and st["attempts"][pk] >= 1 for pk in prereqs)
                tgt_done_or_tried = (st["attempts"][tgt] >= 1) or st["probe_target_ok"]
                probe_done = prereq_failed or tgt_done_or_tried

            if env_done or st["steps"] >= NATIVE_HORIZON or all_tgt_done or probe_done:
                results[st["spec_idx"]] = _finalize_episode(st)
                del batch_slots[s]

    assert all(r is not None for r in results)
    return results  # type: ignore[return-value]


def _finalize_episode(st: Dict[str, Any]) -> Dict[str, Any]:
    sp = st["spec"]
    target_tasks = list(st["target_tasks"])
    sim_mask = compute_obs_satisfaction(st["cur_obs_raw"])
    completed_targets = [t for t in target_tasks if t in st["comp_set"]]
    sim_targets = [t for t in target_tasks if bool(sim_mask[TASK_TO_IDX[t]])]
    n_comp_all = len(st["comp_set"])
    n_comp_tgt = len(completed_targets)
    return {
        "panel": sp["panel"],
        "label": sp["label"],
        "target_tasks": target_tasks,
        "reset_seed": int(sp["reset_seed"]),
        "steps": int(st["steps"]),
        "completed_all": sorted(st["comp_set"]),
        "completed_all_count": int(n_comp_all),
        "completed_targets_count": int(n_comp_tgt),
        "all_targets_success": bool(n_comp_tgt == len(target_tasks)),
        "simultaneous_targets_count": int(len(sim_targets)),
        "simultaneous_all_success": bool(len(sim_targets) == len(target_tasks)),
        "first_hits": {k: int(v) for k, v in st["first_hits"].items()},
        "probe_prereq_done": bool(st["probe_prereq_done"]),
        "probe_target_steps": int(st["probe_target_steps"]),
        "probe_target_ok": bool(st["probe_target_ok"]),
        "probe_incidental": bool(st["probe_incidental"]),
        "final_obs_sha256": hashlib.sha256(st["cur_obs_raw"].astype(np.float32).tobytes()).hexdigest()[:16],
    }


def _load_or_run_eval(
    p_file: Path,
    pool_or_factory: Any,
    ctrl: LoadedController,
    specs: Sequence[Dict[str, Any]],
    fallback_file: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    expected_seeds = [int(sp["reset_seed"]) for sp in specs]
    for cand in (p_file, fallback_file):
        if cand is not None and cand.exists():
            blob = json.loads(cand.read_text())
            rows = blob.get("rows", []) if isinstance(blob, dict) else []
            if (
                isinstance(blob, dict)
                and blob.get("controller") == ctrl.name
                and blob.get("ckpt_sha256") == ctrl.ckpt_sha256
                and len(rows) == len(specs)
                and [int(r.get("reset_seed", -1)) for r in rows] == expected_seeds
            ):
                if cand != p_file:
                    save_json(p_file, blob)
                return rows
    pool = pool_or_factory() if callable(pool_or_factory) else pool_or_factory
    rows = evaluate_specs(pool, ctrl, specs)
    save_json(p_file, {"ckpt_sha256": ctrl.ckpt_sha256, "controller": ctrl.name, "rows": rows})
    return rows


def _build_eval_specs(
    data_summary: Dict[str, Any],
    official_resets: int = 50,
    unseen_resets: int = 20,
    probe_resets: int = 10,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build deterministic episode specs shared by pilot and formal multi-seed evaluation."""
    sanity_ddim_specs = [
        {
            "panel": "sanity_any4",
            "label": "uncond_ddim16",
            "tasks_to_complete": ALL_TASKS,
            "target_tasks": ALL_TASKS,
            "reset_seed": 42000 + i,
            "stop_on_all_targets": False,
        }
        for i in range(official_resets)
    ]
    probe_specs = [
        {
            "panel": "local_probes",
            "label": lbl,
            "tasks_to_complete": ALL_TASKS,
            "target_tasks": ALL_TASKS,
            "prereqs": list(prereqs),
            "probe_skill": tgt,
            "probe_mode": True,
            "stop_on_all_targets": False,
            "reset_seed": 43000 + i,
        }
        for lbl, prereqs, tgt in LOCAL_PROBES
        for i in range(probe_resets)
    ]
    official_specs = [
        {
            "panel": "official_mixed_target",
            "label": "official_4",
            "tasks_to_complete": OFFICIAL_TARGET_4,
            "target_tasks": OFFICIAL_TARGET_4,
            "reset_seed": 44000 + i,
        }
        for i in range(official_resets)
    ]
    sup_specs = [
        {
            "panel": "unseen_supported_10",
            "label": f"sup_{c_idx}",
            "tasks_to_complete": tuple(comb),
            "target_tasks": tuple(comb),
            "reset_seed": 45000 + c_idx * 100 + i,
        }
        for c_idx, comb in enumerate(data_summary["supported_unseen_4task_combos"])
        for i in range(unseen_resets)
    ]
    unsup_specs = [
        {
            "panel": "unseen_unsupported_1",
            "label": f"unsup_{u_idx}",
            "tasks_to_complete": tuple(comb),
            "target_tasks": tuple(comb),
            "reset_seed": 46000 + u_idx * 100 + i,
        }
        for u_idx, comb in enumerate(data_summary["unsupported_unseen_4task_combos"])
        for i in range(unseen_resets)
    ]
    return {
        "sanity_ddim16": sanity_ddim_specs,
        "local_probes": probe_specs,
        "official_mixed_target": official_specs,
        "unseen_supported_10": sup_specs,
        "unseen_unsupported_1": unsup_specs,
    }


def _agg_probe_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_lbl: Dict[str, Any] = {}
    all_overalls: List[float] = []
    for lbl, _, _ in LOCAL_PROBES:
        sub = [r for r in rows if r["label"] == lbl]
        exec_sub = [r for r in sub if r["probe_prereq_done"]]
        noninc_exec = [r for r in exec_sub if not r.get("probe_incidental", False)]
        ov = float(100.0 * np.mean([r["probe_target_ok"] for r in sub])) if sub else 0.0
        all_overalls.append(ov)
        by_lbl[lbl] = {
            "episodes": len(sub),
            "prereq_ok_pct": float(100.0 * np.mean([r["probe_prereq_done"] for r in sub])) if sub else 0.0,
            "overall_success_pct": ov,
            "cond_success_pct": float(100.0 * np.mean([r["probe_target_ok"] for r in exec_sub])) if exec_sub else None,
            "incidental_hits": int(sum(r.get("probe_incidental", False) for r in sub)),
            "mean_target_steps": float(np.mean([r["probe_target_steps"] for r in noninc_exec])) if noninc_exec else None,
        }
    by_lbl["_mean_overall_pct"] = float(np.mean(all_overalls)) if all_overalls else 0.0
    return by_lbl


def summarize_pilot(out_dir: Path = OUT_DIR, seed: int = 2501, eval_resets: int = 50) -> Dict[str, Any]:
    data_summary = json.loads((out_dir / "data/data_summary.json").read_text())
    z = np.load(out_dir / "data/prepared_data.npz")
    obs_mean = z["obs_mean"]
    obs_std = z["obs_std"]
    z.close()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = out_dir / "models" / f"seed_{seed}"
    methods_info = {}
    for m in (
        "uncond_diffusion",
        "gc_diffusion",
        "ours_skill_diffusion",
        "ours_factored_diffusion_50k",
        "ours_factored_diffusion",
        "gc_iql_c1",
        "gc_iql_c8",
        "skill_mlp_bc",
        "ours_factored_mlp_bc",
        "gc_mlp_bc",
    ):
        mp_file = ckpt_dir / f"{m}.json"
        if mp_file.exists():
            methods_info[m] = json.loads(mp_file.read_text())

    eval_dir = out_dir / "pilot_eval" / f"seed_{seed}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pool = KitchenWorkerPool(num_workers=16)
    spec_map = _build_eval_specs(data_summary, official_resets=eval_resets, unseen_resets=10, probe_resets=10)

    try:
        # 1. Sanity Any-4 (uncond_diffusion, DDIM-16 50 resets + DDPM-100 20 resets)
        sanity_summary = {}
        for tag, inf_steps, n_res in [("uncond_ddim16", DDIM_STEPS, eval_resets), ("uncond_ddpm100", DIFF_STEPS, 20)]:
            ctrl = LoadedController("uncond_diffusion", ckpt_dir / "uncond_diffusion.pt", data_summary, obs_mean, obs_std, device, num_inference_steps=inf_steps)
            specs = spec_map["sanity_ddim16"] if tag == "uncond_ddim16" else [dict(sp, label=tag) for sp in spec_map["sanity_ddim16"][:n_res]]
            rows = _load_or_run_eval(eval_dir / f"sanity_{tag}.json", pool, ctrl, specs)
            counts = np.array([r["completed_all_count"] for r in rows])
            sanity_summary[tag] = {
                "episodes": len(rows),
                "p1_pct": float(100.0 * np.mean(counts >= 1)),
                "p2_pct": float(100.0 * np.mean(counts >= 2)),
                "p3_pct": float(100.0 * np.mean(counts >= 3)),
                "p4_pct": float(100.0 * np.mean(counts >= 4)),
                "mean_completed": float(np.mean(counts)),
            }

        # 2. Local 7-skill probes (10 resets each)
        probe_summary = {}
        probe_list = [
            ("ours_skill_diffusion", "ours_skill_diffusion"),
            ("skill_mlp_bc", "skill_mlp_bc"),
            ("ours_factored_diffusion", "ours_factored_diffusion"),
            ("ours_factored_mlp_bc", "ours_factored_mlp_bc"),
        ]
        probe_specs = spec_map["local_probes"]
        for ctrl_name, ckpt_name in probe_list:
            ckpt_f = ckpt_dir / f"{ckpt_name}.pt"
            if not ckpt_f.exists():
                continue
            ctrl = LoadedController(ctrl_name, ckpt_f, data_summary, obs_mean, obs_std, device)
            rows = _load_or_run_eval(eval_dir / f"probes_{ctrl_name}.json", pool, ctrl, probe_specs)
            probe_summary[ctrl_name] = _agg_probe_rows(rows)

        # 3. Official 4-task target (50 resets per controller)
        official_controllers = [
            ("uncond_diffusion", "uncond_diffusion"),
            ("gc_diffusion", "gc_diffusion"),
            ("gc_iql_c1", "gc_iql_c1"),
            ("gc_iql_c8", "gc_iql_c8"),
            ("gc_mlp_bc", "gc_mlp_bc"),
            ("skill_mlp_bc", "skill_mlp_bc"),
            ("ours_wrong_order", "ours_skill_diffusion"),
            ("ours_reversed_order", "ours_skill_diffusion"),
            ("ours_skill_diffusion", "ours_skill_diffusion"),
            ("ours_factored_diffusion_50k", "ours_factored_diffusion_50k"),
            ("ours_factored_diffusion", "ours_factored_diffusion"),
            ("ours_factored_mlp_bc", "ours_factored_mlp_bc"),
            ("ours_factored_wrong_order", "ours_factored_diffusion"),
            ("ours_factored_mlp_wrong_order", "ours_factored_mlp_bc"),
            ("ours_factored_mlp_reversed_order", "ours_factored_mlp_bc"),
        ]
        official_summary = {}
        for ctrl_name, ckpt_name in official_controllers:
            ckpt_f = ckpt_dir / f"{ckpt_name}.pt"
            if not ckpt_f.exists():
                continue
            ctrl = LoadedController(ctrl_name, ckpt_f, data_summary, obs_mean, obs_std, device)
            specs = [
                {
                    "panel": "official_mixed_target",
                    "label": "official_4",
                    "tasks_to_complete": OFFICIAL_TARGET_4,
                    "target_tasks": OFFICIAL_TARGET_4,
                    "reset_seed": 44000 + i,
                }
                for i in range(eval_resets)
            ]
            rows = _load_or_run_eval(eval_dir / f"official_{ctrl_name}.json", pool, ctrl, specs)
            official_summary[ctrl_name] = _agg_eval_rows(rows)

        best_iql = "gc_iql_c8" if (official_summary["gc_iql_c8"]["all4_success_pct"], official_summary["gc_iql_c8"]["mean_completed"]) >= (official_summary["gc_iql_c1"]["all4_success_pct"], official_summary["gc_iql_c1"]["mean_completed"]) else "gc_iql_c1"

        # 4. Unseen 4-task panels (separated cleanly so batch-slot alignment never varies across panels)
        panel_controllers = [
            ("uncond_diffusion", "uncond_diffusion"),
            ("gc_diffusion", "gc_diffusion"),
            (best_iql, best_iql),
            ("gc_mlp_bc", "gc_mlp_bc"),
            ("skill_mlp_bc", "skill_mlp_bc"),
            ("ours_wrong_order", "ours_skill_diffusion"),
            ("ours_reversed_order", "ours_skill_diffusion"),
            ("ours_skill_diffusion", "ours_skill_diffusion"),
            ("ours_factored_diffusion", "ours_factored_diffusion"),
            ("ours_factored_mlp_bc", "ours_factored_mlp_bc"),
            ("ours_factored_wrong_order", "ours_factored_diffusion"),
            ("ours_factored_mlp_wrong_order", "ours_factored_mlp_bc"),
            ("ours_factored_mlp_reversed_order", "ours_factored_mlp_bc"),
        ]
        supported_10 = data_summary["supported_unseen_4task_combos"]
        unsupported_1 = data_summary["unsupported_unseen_4task_combos"]
        unseen_supported_summary = {}
        unseen_unsupported_summary = {}

        sup_specs = [
            {
                "panel": "unseen_supported_10",
                "label": f"sup_{c_idx}",
                "tasks_to_complete": tuple(comb),
                "target_tasks": tuple(comb),
                "reset_seed": 45000 + c_idx * 100 + i,
            }
            for c_idx, comb in enumerate(supported_10)
            for i in range(10)
        ]
        unsup_specs = [
            {
                "panel": "unseen_unsupported_1",
                "label": f"unsup_{u_idx}",
                "tasks_to_complete": tuple(comb),
                "target_tasks": tuple(comb),
                "reset_seed": 46000 + u_idx * 100 + i,
            }
            for u_idx, comb in enumerate(unsupported_1)
            for i in range(10)
        ]

        for ctrl_name, ckpt_name in panel_controllers:
            ckpt_f = ckpt_dir / f"{ckpt_name}.pt"
            if not ckpt_f.exists():
                continue
            ctrl = LoadedController(ctrl_name, ckpt_f, data_summary, obs_mean, obs_std, device)
            sup_rows = _load_or_run_eval(eval_dir / f"unseen_sup_{ctrl_name}.json", pool, ctrl, sup_specs)
            unsup_rows = _load_or_run_eval(eval_dir / f"unseen_unsup_{ctrl_name}.json", pool, ctrl, unsup_specs)
            unseen_supported_summary[ctrl_name] = _agg_eval_rows(sup_rows)
            unseen_unsupported_summary[ctrl_name] = _agg_eval_rows(unsup_rows)
    finally:
        pool.close()

    summary = {
        "complete": True,
        "errors": 0,
        "seed": seed,
        "best_iql": best_iql,
        "models_meta": methods_info,
        "sanity_any4": sanity_summary,
        "local_probes": probe_summary,
        "official_mixed_target": official_summary,
        "unseen_supported_10": unseen_supported_summary,
        "unseen_unsupported_1": unseen_unsupported_summary,
    }
    save_json(out_dir / f"pilot_summary_seed{seed}.json", summary)
    save_json(out_dir / "pilot_summary.json", summary)

    csv_path = out_dir / "pilot_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "controller", "episodes", "all4_success_pct", "mean_completed_of4", "simultaneous_all4_pct", "mean_steps"])
        for pname, pdict in [
            ("official_mixed_target", official_summary),
            ("unseen_supported_10", unseen_supported_summary),
            ("unseen_unsupported_1", unseen_unsupported_summary),
        ]:
            for cname, m in pdict.items():
                w.writerow([pname, cname, m["episodes"], f"{m['all4_success_pct']:.2f}", f"{m['mean_completed']:.3f}", f"{m['simultaneous_all4_pct']:.2f}", f"{m['mean_steps']:.1f}"])
    return summary


def _agg_eval_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    s_all4 = np.array([float(r["all_targets_success"]) for r in rows])
    comp = np.array([float(r["completed_targets_count"]) for r in rows])
    sim4 = np.array([float(r["simultaneous_all_success"]) for r in rows])
    steps = np.array([float(r["steps"]) for r in rows])
    return {
        "episodes": len(rows),
        "all4_success_pct": float(100.0 * np.mean(s_all4)),
        "mean_completed": float(np.mean(comp)),
        "simultaneous_all4_pct": float(100.0 * np.mean(sim4)),
        "mean_steps": float(np.mean(steps)),
        "C_H_over_H": float(np.mean(steps) / NATIVE_HORIZON),
    }


def _assert_finite_nested(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_nested(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_nested(v, f"{path}[{i}]")


def compute_paired_contrast(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 20000,
    seed: int = 20261122,
) -> Dict[str, Any]:
    """Compute paired parametric, nonparametric, and bootstrap contrast stats across seeds."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError(f"Expected matching 1D sequences with len>=2, got {a.shape} and {b.shape}")
    diff = a - b
    n = int(len(diff))
    ddof = 1
    mean_a = float(np.mean(a))
    sd_a = float(np.std(a, ddof=ddof))
    mean_b = float(np.mean(b))
    sd_b = float(np.std(b, ddof=ddof))
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=ddof))
    eps = 1e-9

    if sd_diff <= 1e-12:
        t_stat: Optional[float] = 0.0 if abs(mean_diff) <= eps else None
        cohens_dz: Optional[float] = 0.0 if abs(mean_diff) <= eps else None
        t_p = 1.0 if abs(mean_diff) <= eps else 0.0
    else:
        cohens_dz = float(mean_diff / sd_diff)
        t_res = scipy_stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)

    nz = diff[np.abs(diff) > eps]
    if len(nz) == 0:
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
    else:
        w_res = scipy_stats.wilcoxon(a, b, zero_method="wilcox")
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci95_low = float(np.percentile(boot_means, 2.5))
    ci95_high = float(np.percentile(boot_means, 97.5))

    wins = int(np.sum(diff > eps))
    ties = int(np.sum(np.abs(diff) <= eps))
    losses = int(np.sum(diff < -eps))

    return {
        "n_seeds": n,
        "mean_a": mean_a,
        "sd_a": sd_a,
        "mean_b": mean_b,
        "sd_b": sd_b,
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "cohens_dz": cohens_dz,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "t_stat": t_stat,
        "t_p": t_p,
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def _agg_seed_metric(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if len(arr) >= 2 else 0
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=ddof)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def formal_eval(
    out_dir: Path = OUT_DIR,
    seeds: Sequence[int] = PAPER_SEEDS,
    official_resets: int = 50,
    unseen_resets: int = 20,
    probe_resets: int = 10,
    workers: int = 20,
    shards_only: bool = False,
) -> Dict[str, Any]:
    """Evaluate the five Kitchen panels using the six paper seeds by default."""
    seeds = [int(s) for s in seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected a nonempty list of distinct model seeds")
    data_summary = json.loads((out_dir / "data/data_summary.json").read_text())
    z = np.load(out_dir / "data/prepared_data.npz")
    obs_mean = z["obs_mean"]
    obs_std = z["obs_std"]
    z.close()

    required_models = (
        "uncond_diffusion",
        "gc_iql_c8",
        "gc_diffusion",
        "gc_mlp_bc",
        "skill_mlp_bc",
        "ours_skill_diffusion",
        "ours_factored_mlp_bc",
        "ours_factored_diffusion",
    )
    models_meta: Dict[str, Dict[str, Any]] = {}
    for s in seeds:
        ckpt_dir = out_dir / "models" / f"seed_{s}"
        models_meta[str(s)] = {}
        for m in required_models:
            pt_f = ckpt_dir / f"{m}.pt"
            js_f = ckpt_dir / f"{m}.json"
            if not pt_f.exists() or not js_f.exists():
                raise FileNotFoundError(f"Missing checkpoint or metadata for seed={s}, method={m}: {pt_f}")
            meta = json.loads(js_f.read_text())
            if not meta.get("all_finite", False):
                raise RuntimeError(f"Non-finite training metadata for seed={s}, method={m}: {js_f}")
            models_meta[str(s)][m] = meta

    spec_map = _build_eval_specs(
        data_summary,
        official_resets=official_resets,
        unseen_resets=unseen_resets,
        probe_resets=probe_resets,
    )

    probe_controllers = [
        ("skill_mlp_bc", "skill_mlp_bc"),
        ("ours_factored_mlp_bc", "ours_factored_mlp_bc"),
        ("ours_factored_diffusion", "ours_factored_diffusion"),
    ]
    main_controllers = [
        ("uncond_diffusion", "uncond_diffusion"),
        ("gc_iql_c8", "gc_iql_c8"),
        ("gc_diffusion", "gc_diffusion"),
        ("gc_mlp_bc", "gc_mlp_bc"),
        ("skill_mlp_bc", "skill_mlp_bc"),
        ("ours_skill_diffusion", "ours_skill_diffusion"),
        ("ours_factored_mlp_bc", "ours_factored_mlp_bc"),
        ("ours_factored_diffusion", "ours_factored_diffusion"),
        ("ours_factored_wrong_order", "ours_factored_diffusion"),
        ("ours_factored_mlp_wrong_order", "ours_factored_mlp_bc"),
        ("ours_factored_mlp_reversed_order", "ours_factored_mlp_bc"),
    ]
    unsup_controllers = [
        ("gc_iql_c8", "gc_iql_c8"),
        ("gc_diffusion", "gc_diffusion"),
        ("gc_mlp_bc", "gc_mlp_bc"),
        ("skill_mlp_bc", "skill_mlp_bc"),
        ("ours_skill_diffusion", "ours_skill_diffusion"),
        ("ours_factored_mlp_bc", "ours_factored_mlp_bc"),
        ("ours_factored_diffusion", "ours_factored_diffusion"),
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool_holder: List[Optional[KitchenWorkerPool]] = [None]

    def get_pool() -> KitchenWorkerPool:
        if pool_holder[0] is None:
            pool_holder[0] = KitchenWorkerPool(num_workers=workers)
        return pool_holder[0]

    per_seed: Dict[str, Any] = {}
    sup_by_combo_rows: Dict[str, Dict[str, List[float]]] = {c: {f"sup_{i}": [] for i in range(len(data_summary["supported_unseen_4task_combos"]))} for c, _ in main_controllers}

    try:
        for s in seeds:
            ckpt_dir = out_dir / "models" / f"seed_{s}"
            eval_dir = out_dir / "formal_eval" / f"seed_{s}"
            eval_dir.mkdir(parents=True, exist_ok=True)
            pilot_dir = out_dir / "pilot_eval" / f"seed_{s}"
            fb = pilot_dir if pilot_dir.exists() else None

            seed_rec: Dict[str, Any] = {
                "sanity_any4": {},
                "local_probes": {},
                "official_mixed_target": {},
                "unseen_supported_10": {},
                "unseen_unsupported_1": {},
            }

            # 1. Sanity Any-4
            sanity_ctrl = LoadedController("uncond_diffusion", ckpt_dir / "uncond_diffusion.pt", data_summary, obs_mean, obs_std, device, num_inference_steps=DDIM_STEPS)
            s_rows = _load_or_run_eval(
                eval_dir / "sanity_uncond_ddim16.json",
                get_pool,
                sanity_ctrl,
                spec_map["sanity_ddim16"],
                (fb / "sanity_uncond_ddim16.json") if fb else None,
            )
            counts = np.array([r["completed_all_count"] for r in s_rows])
            seed_rec["sanity_any4"]["uncond_ddim16"] = {
                "episodes": len(s_rows),
                "p1_pct": float(100.0 * np.mean(counts >= 1)),
                "p2_pct": float(100.0 * np.mean(counts >= 2)),
                "p3_pct": float(100.0 * np.mean(counts >= 3)),
                "p4_pct": float(100.0 * np.mean(counts >= 4)),
                "mean_completed": float(np.mean(counts)),
            }

            # 2. Local 7-skill probes (3 controllers)
            for ctrl_name, ckpt_name in probe_controllers:
                ctrl = LoadedController(ctrl_name, ckpt_dir / f"{ckpt_name}.pt", data_summary, obs_mean, obs_std, device)
                p_rows = _load_or_run_eval(
                    eval_dir / f"probes_{ctrl_name}.json",
                    get_pool,
                    ctrl,
                    spec_map["local_probes"],
                    (fb / f"probes_{ctrl_name}.json") if fb else None,
                )
                seed_rec["local_probes"][ctrl_name] = _agg_probe_rows(p_rows)

            # 3 & 4. Official 4-task + Unseen Supported 10 (11 controllers)
            for ctrl_name, ckpt_name in main_controllers:
                ctrl = LoadedController(ctrl_name, ckpt_dir / f"{ckpt_name}.pt", data_summary, obs_mean, obs_std, device)
                off_rows = _load_or_run_eval(
                    eval_dir / f"official_{ctrl_name}.json",
                    get_pool,
                    ctrl,
                    spec_map["official_mixed_target"],
                    (fb / f"official_{ctrl_name}.json") if fb else None,
                )
                sup_rows = _load_or_run_eval(
                    eval_dir / f"unseen_sup_{ctrl_name}.json",
                    get_pool,
                    ctrl,
                    spec_map["unseen_supported_10"],
                    (fb / f"unseen_sup_{ctrl_name}.json") if fb else None,
                )
                seed_rec["official_mixed_target"][ctrl_name] = _agg_eval_rows(off_rows)
                seed_rec["unseen_supported_10"][ctrl_name] = _agg_eval_rows(sup_rows)
                for i in range(len(data_summary["supported_unseen_4task_combos"])):
                    lbl = f"sup_{i}"
                    c_sub = [float(r["all_targets_success"]) for r in sup_rows if r["label"] == lbl]
                    sup_by_combo_rows[ctrl_name][lbl].append(float(100.0 * np.mean(c_sub)))

            # 5. Unseen Unsupported 1 (7 core controllers)
            for ctrl_name, ckpt_name in unsup_controllers:
                ctrl = LoadedController(ctrl_name, ckpt_dir / f"{ckpt_name}.pt", data_summary, obs_mean, obs_std, device)
                unsup_rows = _load_or_run_eval(
                    eval_dir / f"unseen_unsup_{ctrl_name}.json",
                    get_pool,
                    ctrl,
                    spec_map["unseen_unsupported_1"],
                    (fb / f"unseen_unsup_{ctrl_name}.json") if fb else None,
                )
                seed_rec["unseen_unsupported_1"][ctrl_name] = _agg_eval_rows(unsup_rows)

            per_seed[str(s)] = seed_rec
    finally:
        if pool_holder[0] is not None:
            pool_holder[0].close()

    if shards_only:
        return {"complete": True, "errors": 0, "shards_only": True, "seeds": seeds}

    # Cross-seed aggregations
    aggregate: Dict[str, Any] = {
        "sanity_any4": {},
        "local_probes": {},
        "official_mixed_target": {},
        "unseen_supported_10": {},
        "unseen_unsupported_1": {},
    }

    sanity_metrics = ("p1_pct", "p2_pct", "p3_pct", "p4_pct", "mean_completed")
    aggregate["sanity_any4"]["uncond_ddim16"] = {
        "n_seeds": len(seeds),
        "episodes_per_seed": int(per_seed[str(seeds[0])]["sanity_any4"]["uncond_ddim16"]["episodes"]),
        "total_episodes": int(sum(per_seed[str(s)]["sanity_any4"]["uncond_ddim16"]["episodes"] for s in seeds)),
        **{mk: _agg_seed_metric([per_seed[str(s)]["sanity_any4"]["uncond_ddim16"][mk] for s in seeds]) for mk in sanity_metrics},
    }

    for ctrl_name, _ in probe_controllers:
        by_skill = {}
        for lbl, _, _ in LOCAL_PROBES:
            ov_vals = [per_seed[str(s)]["local_probes"][ctrl_name][lbl]["overall_success_pct"] for s in seeds]
            pr_vals = [per_seed[str(s)]["local_probes"][ctrl_name][lbl]["prereq_ok_pct"] for s in seeds]
            cond_vals = [per_seed[str(s)]["local_probes"][ctrl_name][lbl]["cond_success_pct"] for s in seeds if per_seed[str(s)]["local_probes"][ctrl_name][lbl]["cond_success_pct"] is not None]
            st_vals = [per_seed[str(s)]["local_probes"][ctrl_name][lbl]["mean_target_steps"] for s in seeds if per_seed[str(s)]["local_probes"][ctrl_name][lbl]["mean_target_steps"] is not None]
            by_skill[lbl] = {
                "overall_success_pct": _agg_seed_metric(ov_vals),
                "prereq_ok_pct": _agg_seed_metric(pr_vals),
                "cond_success_pct": _agg_seed_metric(cond_vals) if cond_vals else None,
                "mean_target_steps": _agg_seed_metric(st_vals) if st_vals else None,
            }
        mean_all_probes = [
            float(np.mean([per_seed[str(s)]["local_probes"][ctrl_name][lbl]["overall_success_pct"] for lbl, _, _ in LOCAL_PROBES]))
            for s in seeds
        ]
        by_skill["mean_8probes_overall_pct"] = _agg_seed_metric(mean_all_probes)
        aggregate["local_probes"][ctrl_name] = by_skill

    eval_metrics = ("all4_success_pct", "mean_completed", "simultaneous_all4_pct", "mean_steps", "C_H_over_H")
    for panel_name, ctrl_list in [
        ("official_mixed_target", main_controllers),
        ("unseen_supported_10", main_controllers),
        ("unseen_unsupported_1", unsup_controllers),
    ]:
        for ctrl_name, _ in ctrl_list:
            eps_list = [per_seed[str(s)][panel_name][ctrl_name]["episodes"] for s in seeds]
            aggregate[panel_name][ctrl_name] = {
                "n_seeds": len(seeds),
                "episodes_per_seed": int(eps_list[0]),
                "total_episodes": int(sum(eps_list)),
                **{mk: _agg_seed_metric([per_seed[str(s)][panel_name][ctrl_name][mk] for s in seeds]) for mk in eval_metrics},
            }

    per_combo_unseen_supported = {
        ctrl_name: {
            f"sup_{i}": {
                "combo": list(comb),
                **_agg_seed_metric(sup_by_combo_rows[ctrl_name][f"sup_{i}"]),
            }
            for i, comb in enumerate(data_summary["supported_unseen_4task_combos"])
        }
        for ctrl_name, _ in main_controllers
    }

    paired_contrasts: Dict[str, Any] = {}
    if len(seeds) >= 2:
        contrast_pairs_main = [
            ("ours_factored_mlp_bc_vs_gc_mlp_bc", "ours_factored_mlp_bc", "gc_mlp_bc"),
            ("ours_factored_mlp_bc_vs_skill_mlp_bc", "ours_factored_mlp_bc", "skill_mlp_bc"),
            ("ours_factored_mlp_bc_vs_wrong_order", "ours_factored_mlp_bc", "ours_factored_mlp_wrong_order"),
            ("ours_factored_mlp_bc_vs_reversed_order", "ours_factored_mlp_bc", "ours_factored_mlp_reversed_order"),
            ("ours_factored_mlp_bc_vs_gc_diffusion", "ours_factored_mlp_bc", "gc_diffusion"),
            ("ours_factored_mlp_bc_vs_gc_iql_c8", "ours_factored_mlp_bc", "gc_iql_c8"),
            ("ours_factored_diffusion_vs_gc_diffusion", "ours_factored_diffusion", "gc_diffusion"),
            ("ours_factored_diffusion_vs_ours_skill_diffusion", "ours_factored_diffusion", "ours_skill_diffusion"),
            ("ours_factored_diffusion_vs_wrong_order", "ours_factored_diffusion", "ours_factored_wrong_order"),
            ("ours_skill_diffusion_vs_gc_diffusion", "ours_skill_diffusion", "gc_diffusion"),
            ("ours_factored_mlp_bc_vs_ours_factored_diffusion", "ours_factored_mlp_bc", "ours_factored_diffusion"),
        ]
        contrast_pairs_unsup = [
            ("ours_factored_mlp_bc_vs_gc_mlp_bc", "ours_factored_mlp_bc", "gc_mlp_bc"),
            ("ours_factored_mlp_bc_vs_gc_diffusion", "ours_factored_mlp_bc", "gc_diffusion"),
            ("ours_factored_mlp_bc_vs_gc_iql_c8", "ours_factored_mlp_bc", "gc_iql_c8"),
            ("ours_factored_diffusion_vs_gc_diffusion", "ours_factored_diffusion", "gc_diffusion"),
        ]
        for panel_name, pair_list in [
            ("official_mixed_target", contrast_pairs_main),
            ("unseen_supported_10", contrast_pairs_main),
            ("unseen_unsupported_1", contrast_pairs_unsup),
        ]:
            paired_contrasts[panel_name] = {}
            for cname, a_name, b_name in pair_list:
                paired_contrasts[panel_name][cname] = {
                    mk: compute_paired_contrast(
                        [per_seed[str(s)][panel_name][a_name][mk] for s in seeds],
                        [per_seed[str(s)][panel_name][b_name][mk] for s in seeds],
                    )
                    for mk in ("all4_success_pct", "mean_completed", "simultaneous_all4_pct", "mean_steps")
                }

        paired_contrasts["local_probes"] = {}
        for cname, a_name, b_name in [
            ("ours_factored_mlp_bc_vs_skill_mlp_bc", "ours_factored_mlp_bc", "skill_mlp_bc"),
            ("ours_factored_mlp_bc_vs_ours_factored_diffusion", "ours_factored_mlp_bc", "ours_factored_diffusion"),
        ]:
            paired_contrasts["local_probes"][cname] = {
                "mean_8probes_overall_pct": compute_paired_contrast(
                    aggregate["local_probes"][a_name]["mean_8probes_overall_pct"]["values"],
                    aggregate["local_probes"][b_name]["mean_8probes_overall_pct"]["values"],
                ),
                "light_switch_overall_pct": compute_paired_contrast(
                    aggregate["local_probes"][a_name]["light_switch"]["overall_success_pct"]["values"],
                    aggregate["local_probes"][b_name]["light_switch"]["overall_success_pct"]["values"],
                ),
            }

    summary = {
        "complete": True,
        "errors": 0,
        "seeds": seeds,
        "config": {
            "official_resets": official_resets,
            "unseen_resets": unseen_resets,
            "probe_resets": probe_resets,
        },
        "models_meta": models_meta,
        "aggregate": aggregate,
        "per_combo_unseen_supported": per_combo_unseen_supported,
        "paired_contrasts": paired_contrasts,
        "per_seed": per_seed,
    }
    _assert_finite_nested(summary)
    save_json(out_dir / "formal_summary.json", summary)

    csv_path = out_dir / "formal_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "panel", "controller", "n_seeds", "total_episodes",
            "all4_mean_pct", "all4_sd_pct",
            "mean_completed_mean", "mean_completed_sd",
            "sim4_mean_pct", "sim4_sd_pct",
            "mean_steps_mean", "mean_steps_sd",
            "C_H_over_H_mean",
        ])
        for pname in ("official_mixed_target", "unseen_supported_10", "unseen_unsupported_1"):
            for cname, m in aggregate[pname].items():
                w.writerow([
                    pname, cname, m["n_seeds"], m["total_episodes"],
                    f"{m['all4_success_pct']['mean']:.2f}", f"{m['all4_success_pct']['sd']:.2f}",
                    f"{m['mean_completed']['mean']:.3f}", f"{m['mean_completed']['sd']:.3f}",
                    f"{m['simultaneous_all4_pct']['mean']:.2f}", f"{m['simultaneous_all4_pct']['sd']:.2f}",
                    f"{m['mean_steps']['mean']:.1f}", f"{m['mean_steps']['sd']:.1f}",
                    f"{m['C_H_over_H']['mean']:.3f}",
                ])
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")

    tr = sub.add_parser("train")
    tr.add_argument(
        "--method",
        required=True,
        choices=["uncond_diffusion", "gc_diffusion", "ours_skill_diffusion", "ours_factored_diffusion", "gc_iql_c1", "gc_iql_c8", "skill_mlp_bc", "ours_factored_mlp_bc", "gc_mlp_bc"],
    )
    tr.add_argument("--seed", type=int, default=2501)
    tr.add_argument("--updates", type=int, default=100000)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--no-bf16", action="store_true")
    tr.add_argument("--no-cudagraph", action="store_true")

    ev = sub.add_parser("pilot-eval")
    ev.add_argument("--seed", type=int, default=2501)
    ev.add_argument("--resets", type=int, default=50)

    fe = sub.add_parser("formal-eval")
    fe.add_argument("--seeds", type=str, default=",".join(map(str, PAPER_SEEDS)))
    fe.add_argument("--workers", type=int, default=20)
    fe.add_argument("--official-resets", type=int, default=50)
    fe.add_argument("--unseen-resets", type=int, default=20)
    fe.add_argument("--probe-resets", type=int, default=10)
    fe.add_argument("--shards-only", action="store_true")

    args = p.parse_args()
    if args.cmd == "prepare":
        res = prepare_dataset()
        print(json.dumps({k: res[k] for k in ("episodes", "valid_transitions", "total_segments", "topological_order", "median_rel_hit_order", "fold90_exact_recoveries", "pairwise_strict_inversions", "option_horizons")}, indent=2))
    elif args.cmd == "train":
        train_model(args.method, args.seed, args.updates, args.batch_size, use_bf16=not args.no_bf16, use_cudagraph=not args.no_cudagraph)
    elif args.cmd == "pilot-eval":
        res = summarize_pilot(seed=args.seed, eval_resets=args.resets)
        print(json.dumps({"complete": res["complete"], "errors": res["errors"], "sanity_any4": res["sanity_any4"], "official_mixed_target": res["official_mixed_target"], "unseen_supported_10": res["unseen_supported_10"]}, indent=2))
    elif args.cmd == "formal-eval":
        seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        res = formal_eval(
            seeds=seed_list,
            official_resets=args.official_resets,
            unseen_resets=args.unseen_resets,
            probe_resets=args.probe_resets,
            workers=args.workers,
            shards_only=args.shards_only,
        )
        if args.shards_only:
            print(json.dumps(res, indent=2))
        else:
            print(json.dumps({"complete": res["complete"], "errors": res["errors"], "seeds": res["seeds"], "aggregate": res["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
