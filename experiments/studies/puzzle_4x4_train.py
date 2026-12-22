#!/usr/bin/env python3
"""Appendix D.2 (Puzzle 4x4 train): Download official puzzle-4x4-play-v0, discover rank-12/nullity-4 GF(2) dictionary,
and train all eight local actors (seeds 2501-2508, 20,000 updates, batch size 256).
"""
from __future__ import annotations

import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path as _CompatPath
import sys as _compat_sys
_compat_root = str(_CompatPath(__file__).resolve().parents[2])
if _compat_root not in _compat_sys.path:
    _compat_sys.path.insert(0, _compat_root)
from experiments import _compat as fcntl
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VENDORED_ORS = ROOT / 'third_party/occupancy_reward_shaping'
IMPLS = VENDORED_ORS / 'impls'
for _p in (ROOT, VENDORED_ORS, IMPLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.studies.gf2_rref import GF2RREFSystem, decode_semantic_bits
from experiments.studies import OGBENCH_DIR
from experiments.studies.puzzle_board_scaling import build_lightsout_matrix

DATASET_URL = 'https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x4-play-v0.npz'
DATASET_PATH = OGBENCH_DIR / 'puzzle-4x4-play-v0.npz'
EXPECTED_BYTES = 262_414_247
OUT_DIR = ROOT / 'results/studies/puzzle_4x4'
ACTOR_SEEDS = tuple(range(2501, 2509))
UPDATES_DEFAULT = 20_000
BATCH_SIZE = 256
OPTION_HORIZON = 48
N_BITS = 16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset(path: Path = DATASET_PATH) -> Path:
    """Download official puzzle-4x4-play-v0.npz via multi-stream HTTP ranges if absent, and validate arrays."""
    if path.is_file() and path.stat().st_size == EXPECTED_BYTES:
        _validate_dataset(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replicas share the same resumable chunks.
    with path.with_suffix('.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and path.stat().st_size == EXPECTED_BYTES:
            _validate_dataset(path)
        else:
            _download_dataset(path)
    return path


def _validate_dataset(path: Path) -> None:
    if path.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(f'Unexpected size {path.stat().st_size} != {EXPECTED_BYTES}')
    with np.load(path) as d:
        if d['observations'].shape[1] != 19 + 4 * N_BITS or d['actions'].shape[1] != 5:
            raise ValueError(f'Unexpected Puzzle observation or action dimensions in {path}')


def _download_dataset(path: Path) -> None:
    if shutil.disk_usage(path.parent).free < 2 * 1024**3:
        raise RuntimeError('Insufficient disk space for puzzle-4x4-play-v0.npz download')

    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    # Persistent chunk directory so any already-completed chunks are reused cleanly
    chunk_dir = path.with_name(path.name + '.chunks')
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = 512 * 1024  # 512 KiB -> 501 chunks (~30s/chunk at 15 KB/s << 240s max-time)
    ranges = [(i, i * chunk_size, min((i + 1) * chunk_size - 1, EXPECTED_BYTES - 1))
              for i in range((EXPECTED_BYTES + chunk_size - 1) // chunk_size)]

    def _fetch_chunk(item: tuple[int, int, int]) -> int:
        idx, start, end = item
        expected_len = end - start + 1
        cpath = chunk_dir / f'chunk_{idx:04d}'
        if cpath.exists() and cpath.stat().st_size == expected_len:
            return expected_len
        ctmp = chunk_dir / f'chunk_{idx:04d}.part'
        for attempt in range(5):
            if ctmp.exists() and ctmp.stat().st_size >= expected_len:
                ctmp.unlink(missing_ok=True)
            # Resume a partial chunk by requesting only the missing byte range.
            if ctmp.exists() and 0 < ctmp.stat().st_size < expected_len:
                cur_sz = ctmp.stat().st_size
                cmd_part = chunk_dir / f'chunk_{idx:04d}.tail'
                cmd_tail = [
                    'curl', '-fL', '-sS', '--connect-timeout', '15', '--max-time', '240',
                    '-r', f'{start + cur_sz}-{end}', '-o', str(cmd_part), DATASET_URL,
                ]
                res = subprocess.run(cmd_tail, check=False)
                if res.returncode == 0 and cmd_part.exists() and cur_sz + cmd_part.stat().st_size == expected_len:
                    with ctmp.open('ab') as fp:
                        fp.write(cmd_part.read_bytes())
                    cmd_part.unlink(missing_ok=True)
                    os.replace(ctmp, cpath)
                    return expected_len
                cmd_part.unlink(missing_ok=True)
                ctmp.unlink(missing_ok=True)
            else:
                cmd = [
                    'curl', '-fL', '-sS', '--connect-timeout', '15', '--max-time', '240',
                    '-r', f'{start}-{end}', '-o', str(ctmp), DATASET_URL,
                ]
                res = subprocess.run(cmd, check=False)
                if res.returncode == 0 and ctmp.exists() and ctmp.stat().st_size == expected_len:
                    os.replace(ctmp, cpath)
                    return expected_len
        raise RuntimeError(f'Failed to download chunk {idx} ({start}-{end}) after 5 attempts')

    print(f'Downloading {DATASET_URL} ({EXPECTED_BYTES / 1e6:.1f} MB) in {len(ranges)}x512KB chunks (48 workers) -> {path} ...', flush=True)
    t_dl = time.monotonic()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=48) as pool:
        for sz in pool.map(_fetch_chunk, ranges):
            done_bytes += sz
            if done_bytes % (32 * 1024 * 1024) < chunk_size or done_bytes == EXPECTED_BYTES:
                print(f'  downloaded {done_bytes / 1e6:.1f}/{EXPECTED_BYTES / 1e6:.1f} MB ({time.monotonic() - t_dl:.1f}s)', flush=True)
    assert done_bytes == EXPECTED_BYTES
    with tmp.open('wb') as out_f:
        for idx, _, _ in ranges:
            out_f.write((chunk_dir / f'chunk_{idx:04d}').read_bytes())
    _validate_dataset(tmp)
    os.replace(tmp, path)
    shutil.rmtree(chunk_dir)
    print(f'Download verified ({EXPECTED_BYTES} bytes) in {time.monotonic() - t_dl:.1f}s', flush=True)


def extract_events_4x4(raw: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Extract clean single-event semantic transitions using the exact paper window rule."""
    terminals = np.asarray(raw['terminals'], dtype=bool)
    ends = np.flatnonzero(terminals)
    starts = np.r_[0, ends[:-1] + 1]
    obs = raw['observations']
    decoded = decode_semantic_bits(obs, N_BITS)
    delta = (decoded[:-1] ^ decoded[1:]).astype(np.uint8)
    transitions = np.flatnonzero(np.any(delta, axis=1) & ~terminals[:-1])
    effect = delta[transitions].copy()
    trajectory = np.searchsorted(ends, transitions)
    previous = np.r_[-1, transitions[:-1]]
    different = np.r_[True, trajectory[1:] != trajectory[:-1]]
    previous[different] = starts[trajectory[different]] - 1
    gap = transitions - previous
    window = np.maximum(previous + 1, transitions - (OPTION_HORIZON - 1))
    return dict(
        transition_index=transitions,
        trajectory_id=trajectory,
        window_start=window,
        gap=gap,
        effect=effect,
    ), starts, ends


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def build_4x4_source(dataset_path: Path) -> dict[str, Any]:
    """Build disjoint dictionary_0/dictionary_1/fit/guard splits and fit GF(2) RREF basis."""
    source_dir = OUT_DIR / 'source'
    source_dir.mkdir(parents=True, exist_ok=True)
    summary_file = source_dir / 'source_summary.json'

    lock_file = (source_dir / 'source.lock').open('w')
    fcntl.flock(lock_file, fcntl.LOCK_EX)
    try:
        if (
            summary_file.exists()
            and (source_dir / 'effect_dictionary.npz').exists()
            and (source_dir / 'fit_events.npz').exists()
        ):
            prev = json.loads(summary_file.read_text())
            if prev.get('complete') and int(prev.get('rank', 0)) == 12:
                return prev

        t0 = time.monotonic()
        with np.load(dataset_path) as d:
            raw = {k: d[k] for k in ('observations', 'actions', 'terminals')}

        ev, starts, ends = extract_events_4x4(raw)
        n_traj = len(ends)
        rng = np.random.default_rng(np.random.SeedSequence([20261121, 202, 44]))
        perm = rng.permutation(n_traj)
        a = int(n_traj * 0.1)
        b = int(n_traj * 0.6)
        roles = ['dictionary_0', 'dictionary_1', 'fit', 'guard']
        role_ids = [perm[:a], perm[a:2 * a], perm[2 * a:2 * a + b], perm[2 * a + b:]]
        masks = [np.isin(ev['trajectory_id'], ids) for ids in role_ids]

        proto_d0 = np.unique(ev['effect'][masks[0]], axis=0)
        proto_d1 = np.unique(ev['effect'][masks[1]], axis=0)
        assert np.array_equal(proto_d0, proto_d1), 'dictionary_0 and dictionary_1 prototypes disagree!'
        prototypes = proto_d0.astype(np.uint8)
        assert prototypes.shape == (N_BITS, N_BITS), f'Expected (16, 16) prototypes, got {prototypes.shape}'

        rref = GF2RREFSystem(prototypes)
        assert rref.rank == 12 and rref.nullity == 4, f'Expected rank=12, nullity=4; got {rref.rank}/{rref.nullity}'

        # Diagnostic check: verify learned prototypes match exact 4x4 LightsOut effect set up to permutation
        ref_proto = build_lightsout_matrix(4, 4)
        assert np.array_equal(np.unique(ref_proto, axis=0), np.unique(prototypes, axis=0)), 'Learned prototypes mismatch true 4x4 LightsOut generators'

        codebook = {tuple(p): i for i, p in enumerate(prototypes.tolist())}
        labels = np.array([codebook.get(tuple(e), -1) for e in ev['effect'].tolist()], dtype=np.int64)
        no_extra_fit_guard = bool(np.all(labels[masks[2] | masks[3]] >= 0))
        assert no_extra_fit_guard, 'Unexpected extra compound deltas in 4x4 fit/guard splits'

        counts = [np.bincount(labels[mask & (labels >= 0)], minlength=N_BITS).tolist() for mask in masks]
        design = masks[0] | masks[1] | masks[2]
        coverage = [float(np.mean(ev['gap'][design & (labels == k)] <= OPTION_HORIZON)) for k in range(N_BITS)]
        assert min(coverage) >= 0.99, f'Low H=48 coverage: {min(coverage)}'

        _atomic_npz(
            source_dir / 'effect_dictionary.npz',
            prototypes=prototypes,
            R=rref.R,
            U=rref.U,
            nullspace_basis=rref.nullspace_basis,
            pivot_cols=np.asarray(rref.pivot_cols, dtype=np.int64),
            free_cols=np.asarray(rref.free_cols, dtype=np.int64),
            rank=np.asarray(rref.rank, dtype=np.int64),
            nullity=np.asarray(rref.nullity, dtype=np.int64),
        )

        fit_idx = np.flatnonzero(masks[2] & (labels >= 0))
        fit_idx = fit_idx[np.argsort(labels[fit_idx], kind='stable')]
        offsets = np.r_[0, np.cumsum(np.bincount(labels[fit_idx], minlength=N_BITS))]
        _atomic_npz(
            source_dir / 'fit_events.npz',
            transition_index=ev['transition_index'][fit_idx],
            window_start=ev['window_start'][fit_idx],
            trajectory_id=ev['trajectory_id'][fit_idx],
            gap=ev['gap'][fit_idx],
            true_label=labels[fit_idx],
            effect_offsets=offsets,
        )

        tmp_part = source_dir / f'trajectory_partition.csv.tmp.{os.getpid()}'
        with tmp_part.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['role', 'trajectory_id'])
            for role, ids in zip(roles, role_ids):
                w.writerows((role, int(i)) for i in ids)
        os.replace(tmp_part, source_dir / 'trajectory_partition.csv')

        summary = dict(
            complete=True,
            environment='puzzle-4x4-play-v0',
            dataset=str(dataset_path),
            dataset_sha256=sha256_file(dataset_path),
            n_bits=N_BITS,
            n_skills=len(prototypes),
            trajectories_total=n_traj,
            transitions_total=len(raw['observations']),
            events_total=len(ev['effect']),
            rank=int(rref.rank),
            nullity=int(rref.nullity),
            pivot_cols=rref.pivot_cols,
            free_cols=rref.free_cols,
            dictionary_folds_equal=True,
            matches_true_lightsout_set=True,
            no_fit_or_guard_extra_effect=no_extra_fit_guard,
            guard_used_for_model_fitting=False,
            min_fit_coverage_h48=float(min(coverage)),
            role_trajectory_counts={r: len(ids) for r, ids in zip(roles, role_ids)},
            role_event_counts={r: int(sum(c)) for r, c in zip(roles, counts)},
            min_skill_count_fit=int(min(counts[2])),
            min_skill_count_guard=int(min(counts[3])),
            design_fit_coverage=coverage,
            wall_seconds=time.monotonic() - t0,
        )
        tmp_sum = source_dir / f'source_summary.json.tmp.{os.getpid()}'
        tmp_sum.write_text(json.dumps(summary, indent=2) + '\n')
        os.replace(tmp_sum, summary_file)
        print(f'4x4_SOURCE_READY rank={rref.rank}/16 nullity={rref.nullity} events={len(ev["effect"])} min_cov={min(coverage):.6f}', flush=True)
        return summary
    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


def train_replica(
    replica: int,
    updates: int,
    raw: dict[str, np.ndarray],
    prototypes: np.ndarray,
    fit_data: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Train one local actor using the paired local behavior-cloning protocol."""
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    from experiments.composition_models import LocalBC, LocalGCActor
    from third_party.horizon_reduction.utils.flax_utils import TrainState

    jax.config.update('jax_default_matmul_precision', 'highest')
    seed = ACTOR_SEEDS[replica]
    actor_dir = OUT_DIR / 'actors' / f'replica_{replica}'
    actor_dir.mkdir(parents=True, exist_ok=True)
    summary_file = actor_dir / 'training_summary.json'
    ckpt_file = actor_dir / f'actor_{updates}.pkl.gz'

    assert updates > 0, f'updates must be positive, got {updates}'
    if summary_file.exists() and ckpt_file.exists():
        prev = json.loads(summary_file.read_text())
        if (
            prev.get('complete')
            and int(prev.get('updates', -1)) == updates
            and int(prev.get('batch_size', -1)) == BATCH_SIZE
            and prev.get('checkpoint_sha256') == sha256_file(ckpt_file)
        ):
            return prev

    t0 = time.monotonic()
    obs_dim = 19 + 4 * N_BITS
    model_def = LocalGCActor(hidden_dims=(256, 256), action_dim=5, layer_norm=True, const_std=True)
    dummy_obs = jnp.zeros((1, obs_dim), dtype=jnp.float32)
    dummy_eff = jnp.zeros((1, N_BITS), dtype=jnp.float32)
    params = model_def.init(jax.random.PRNGKey(seed), dummy_obs, dummy_eff)['params']
    bc = LocalBC(TrainState.create(model_def, params, tx=optax.adam(3e-4)))

    @jax.jit
    def update_block(agent: LocalBC, batches: dict[str, jax.Array]):
        def one(a, b):
            return a.update(b)
        new_agent, info = jax.lax.scan(one, agent, batches)
        return new_agent, jax.tree_util.tree_map(lambda x: x.mean(axis=0), info)

    transitions = fit_data['transition_index']
    starts = fit_data['window_start']
    labels = fit_data['true_label']
    offsets = fit_data['effect_offsets']
    proto_f32 = prototypes.astype(np.float32)
    obs_all = raw['observations'].astype(np.float32, copy=False)
    act_all = raw['actions'].astype(np.float32, copy=False)

    rng = np.random.default_rng(np.random.SeedSequence([20261121, 204, replica]))
    block = 100
    completed = 0
    metrics_rows = []
    while completed < updates:
        cur_block = min(block, updates - completed)
        effects = rng.integers(N_BITS, size=(cur_block, BATCH_SIZE))
        counts = offsets[effects + 1] - offsets[effects]
        assert np.all(counts > 0)
        events = offsets[effects] + np.floor(rng.random((cur_block, BATCH_SIZE)) * counts).astype(np.int64)
        rows = starts[events] + np.floor(rng.random((cur_block, BATCH_SIZE)) * (transitions[events] - starts[events] + 1)).astype(np.int64)
        blabels = labels[events]
        batch_dict = dict(
            observations=obs_all[rows],
            actions=act_all[rows],
            effects=proto_f32[blabels],
        )
        bc, info = update_block(bc, batch_dict)
        completed += cur_block
        if completed % 1000 == 0 or completed == updates:
            info_np = jax.device_get(info)
            loss_val = float(info_np['actor_loss'])
            mse_val = float(info_np['mse'])
            if not (np.isfinite(loss_val) and np.isfinite(mse_val)):
                raise FloatingPointError(f'Nonfinite training metric at replica={replica} step={completed}')
            metrics_rows.append(dict(updates=completed, actor_loss=loss_val, mse=mse_val, wall_seconds=time.monotonic() - t0))

    with (actor_dir / 'train.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        w.writeheader()
        w.writerows(metrics_rows)

    spec = dict(
        observation_dim=obs_dim,
        effect_dim=N_BITS,
        action_dim=5,
        hidden_dims=(256, 256),
        layer_norm=True,
        const_std=True,
        learning_rate=3e-4,
    )
    payload = dict(
        spec=spec,
        actor_state=flax.serialization.to_state_dict(jax.device_get(bc.network)),
        actor_seed=seed,
        method='canonical',
        updates=completed,
        batch_size=BATCH_SIZE,
        source=str(OUT_DIR / 'source'),
        training_dataset=str(DATASET_PATH),
    )
    tmp_ckpt = ckpt_file.with_name(ckpt_file.name + '.tmp')
    with gzip.open(tmp_ckpt, 'wb', compresslevel=1) as f:
        pickle.dump(payload, f, protocol=5)
    os.replace(tmp_ckpt, ckpt_file)

    summary = dict(
        complete=True,
        replica=replica,
        seed=seed,
        updates=completed,
        batch_size=BATCH_SIZE,
        backend=str(jax.default_backend()),
        final_actor_loss=metrics_rows[-1]['actor_loss'],
        final_mse=metrics_rows[-1]['mse'],
        checkpoint=str(ckpt_file),
        checkpoint_sha256=sha256_file(ckpt_file),
        wall_seconds=time.monotonic() - t0,
    )
    summary_file.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'TRAINED 4x4 replica={replica} seed={seed} updates={completed} loss={summary["final_actor_loss"]:.4f} mse={summary["final_mse"]:.5f} ({summary["wall_seconds"]:.1f}s)', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--updates', type=int, default=UPDATES_DEFAULT)
    p.add_argument('--replicas', nargs='+', type=int, choices=range(len(ACTOR_SEEDS)), default=list(range(8)))
    args = p.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_path = ensure_dataset()
    source_summary = build_4x4_source(ds_path)

    with np.load(ds_path) as d:
        raw = {k: d[k] for k in ('observations', 'actions', 'terminals')}
    with np.load(OUT_DIR / 'source/effect_dictionary.npz') as d:
        prototypes = d['prototypes'].astype(np.uint8)
    with np.load(OUT_DIR / 'source/fit_events.npz') as d:
        fit_data = {k: d[k] for k in ('transition_index', 'window_start', 'true_label', 'effect_offsets')}

    actor_summaries = [train_replica(r, args.updates, raw, prototypes, fit_data) for r in args.replicas]

    # Compare the first requested actor with a fresh CPU process, even on CPU-only hosts.
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    from experiments.composition_models import LocalBC, LocalGCActor
    from third_party.horizon_reduction.utils.flax_utils import TrainState

    jax.config.update('jax_default_matmul_precision', 'highest')
    ckpt0 = Path(actor_summaries[0]['checkpoint'])
    with gzip.open(ckpt0, 'rb') as f:
        saved0 = pickle.load(f)
    spec = saved0['spec']
    mdef = LocalGCActor(hidden_dims=tuple(spec['hidden_dims']), action_dim=spec['action_dim'], layer_norm=True, const_std=True)
    p0 = mdef.init(jax.random.PRNGKey(saved0['actor_seed']), jnp.zeros((1, spec['observation_dim'])), jnp.zeros((1, spec['effect_dim'])))['params']
    st = TrainState.create(mdef, p0, tx=optax.adam(spec['learning_rate']))
    st = flax.serialization.from_state_dict(st, saved0['actor_state'])
    sample_obs = raw['observations'][:16].astype(np.float32)
    sample_eff = np.tile(prototypes[0][None, :].astype(np.float32), (16, 1))
    backend = jax.default_backend()
    reference = np.asarray(LocalBC(st).actions(sample_obs, sample_eff))

    parity_tmp = OUT_DIR / f'parity_cpu_{os.getpid()}.npz'
    np.savez(parity_tmp, obs=sample_obs, eff=sample_eff, reference=reference)
    cpu_code = (
        "import os, gzip, pickle, numpy as np, jax, jax.numpy as jnp, flax, optax\n"
        "from experiments.composition_models import LocalBC, LocalGCActor\n"
        "from third_party.horizon_reduction.utils.flax_utils import TrainState\n"
        "jax.config.update('jax_default_matmul_precision', 'highest')\n"
        f"with gzip.open({repr(str(ckpt0))}, 'rb') as f: s = pickle.load(f)\n"
        "sp = s['spec']\n"
        "md = LocalGCActor(hidden_dims=tuple(sp['hidden_dims']), action_dim=sp['action_dim'], layer_norm=True, const_std=True)\n"
        "p = md.init(jax.random.PRNGKey(s['actor_seed']), jnp.zeros((1, sp['observation_dim'])), jnp.zeros((1, sp['effect_dim'])))['params']\n"
        "st = flax.serialization.from_state_dict(TrainState.create(md, p, tx=optax.adam(sp['learning_rate'])), s['actor_state'])\n"
        f"d = np.load({repr(str(parity_tmp))})\n"
        "out_cpu = np.asarray(LocalBC(st).actions(d['obs'], d['eff']))\n"
        "print(float(np.max(np.abs(out_cpu - d['reference']))))\n"
    )
    cpu_env = dict(
        os.environ,
        JAX_PLATFORMS='cpu',
        CUDA_VISIBLE_DEVICES='',
        PYTHONPATH=os.pathsep.join([str(ROOT), str(VENDORED_ORS), str(IMPLS)]),
    )
    try:
        res_cpu = subprocess.run([sys.executable, '-c', cpu_code], env=cpu_env, capture_output=True, text=True, check=True)
        max_diff = float(res_cpu.stdout.strip().splitlines()[-1])
    finally:
        parity_tmp.unlink(missing_ok=True)
    assert max_diff < 1e-4, f'{backend} vs CPU parity diff {max_diff} exceeded 1e-4'

    # Merge all completed replica training summaries cleanly under flock so partial --replicas never clobber
    actors_root = OUT_DIR / 'actors'
    manifest_lock = (actors_root / 'manifest.lock').open('w')
    fcntl.flock(manifest_lock, fcntl.LOCK_EX)
    try:
        merged_actors = []
        for rep_idx in range(8):
            sf = actors_root / f'replica_{rep_idx}' / 'training_summary.json'
            if sf.exists():
                rec = json.loads(sf.read_text())
                if rec.get('complete') and int(rec.get('updates', -1)) == args.updates and Path(rec['checkpoint']).is_file():
                    merged_actors.append(rec)
        manifest = dict(
            complete=(len(merged_actors) == 8),
            updates=args.updates,
            batch_size=BATCH_SIZE,
            parity_replica=actor_summaries[0]['replica'],
            parity_backend=backend,
            max_abs_diff_vs_cpu=max_diff,
            wall_seconds=time.monotonic() - t0,
            source_rank=source_summary['rank'],
            source_nullity=source_summary['nullity'],
            actors=merged_actors,
        )
        tmp_man = actors_root / f'manifest.json.tmp.{os.getpid()}'
        tmp_man.write_text(json.dumps(manifest, indent=2) + '\n')
        os.replace(tmp_man, actors_root / 'manifest.json')
    finally:
        fcntl.flock(manifest_lock, fcntl.LOCK_UN)
        manifest_lock.close()
    print(f'PUZZLE_4X4_TRAIN_COMPLETE in {manifest["wall_seconds"]:.1f}s | replicas_ready={len(merged_actors)}/8 | {backend}_vs_cpu_diff={max_diff:.2e}', flush=True)


if __name__ == '__main__':
    main()
