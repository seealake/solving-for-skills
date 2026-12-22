"""Official play-policy data collection with ordinary per-trajectory NPZ files."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
os.environ.setdefault('MUJOCO_GL', 'egl')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/occupancy_reward_shaping'))
import numpy as np
from experiments.puzzle_evaluation_config import OUTPUT, ENVIRONMENTS, seed
from experiments.puzzle_execution import make_env
DATA_ROOT = Path('datasets/topology')
TRAJECTORIES = {'puzzle_4x5': 3000, 'puzzle_4x6': 5000}

def dataset_path(environment, variant):
    return DATA_ROOT / environment / f'variant_{variant}'

def load_raw(path, keys=('observations', 'actions', 'terminals')):
    path = Path(path)
    if path.is_file():
        with np.load(path) as data:
            return {k: data[k] for k in keys}
    summary = json.loads((path / 'collection_summary.json').read_text())
    if not summary.get('complete'):
        raise RuntimeError('Dataset collection is incomplete')
    files = sorted((path / 'train').glob('trajectory_*.npz'))
    assert len(files) == summary['train_trajectories']
    with np.load(files[0]) as first:
        arrays = {k: np.empty((len(files) * 1001, *first[k].shape[1:]), dtype=first[k].dtype) for k in keys}
    for i, file in enumerate(files):
        with np.load(file) as shard:
            assert len(shard['observations']) == 1001 and bool(shard['terminals'][-1])
            for k in keys:
                arrays[k][i * 1001:(i + 1) * 1001] = shard[k]
    return arrays

def compact(raw):
    data = {k: raw[k].astype(np.float32, copy=False) for k in ['observations', 'actions', 'terminals']}
    data['valids'] = 1 - data['terminals']
    data['terminals'] = np.minimum(data['terminals'] + np.concatenate([data['terminals'][1:], [1.0]]), 1).astype(np.float32)
    return data

def init_worker():
    cpus = sorted(os.sched_getaffinity(0))
    (os.sched_setaffinity(0, {cpus[(mp.current_process()._identity[-1] - 1) % len(cpus)]}) if hasattr(os, 'sched_setaffinity') else None)

def collect_group(job):
    from ogbench.manipspace.oracles.plan.button_plan import ButtonPlanOracle
    environment, variant, trajectories = job
    env = make_env(environment, variant, collection=True)
    oracle = ButtonPlanOracle(env=env, noise=0.1, noise_smoothing=0.5, gripper_always_closed=True)
    rows = []
    try:
        for trajectory in trajectories:
            split = 'train' if trajectory < TRAJECTORIES[environment] else 'validation'
            path = dataset_path(environment, variant) / split / f'trajectory_{trajectory:05d}.npz'
            if path.exists():
                with np.load(path) as data:
                    assert len(data['observations']) == 1001 and bool(data['terminals'][-1])
                rows.append(dict(trajectory=trajectory, split=split, steps=1001, reused=True, wall_seconds=0, bytes=path.stat().st_size))
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(path.parent).free < 5 * 1024 ** 3:
                raise RuntimeError('System disk reserve reached; collection paused without changing its target size')
            rs = seed('collection', environment, variant=variant, task=trajectory)
            ac = seed('action_space', environment, variant=variant, task=trajectory, axis=9)
            np.random.seed(rs)
            env.action_space.seed(ac)
            obs, info = env.reset(seed=rs)
            oracle.reset(obs, info)
            records = {k: [] for k in ['observations', 'actions', 'terminals', 'qpos', 'qvel', 'button_states']}
            began = time.monotonic()
            for step in range(1001):
                np.random.rand()
                action = np.clip(np.asarray(oracle.select_action(obs, info)), -1, 1)
                next_obs, _, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                if oracle.done:
                    next_target_obs, next_target_info = env.unwrapped.set_new_target(p_stack=0.5)
                    oracle.reset(next_target_obs, next_target_info)
                for key, value in [('observations', obs), ('actions', action), ('terminals', done), ('qpos', info['prev_qpos']), ('qvel', info['prev_qvel']), ('button_states', info['prev_button_states'])]:
                    records[key].append(value)
                obs = next_obs
                assert done == (step == 1000), 'Unexpected collection trajectory length'
            arrays = {k: np.asarray(v, dtype=bool if k == 'terminals' else np.int64 if k == 'button_states' else np.float32) for k, v in records.items()}
            temp = path.with_name(path.stem + '.tmp.npz')
            np.savez_compressed(temp, **arrays)
            os.replace(temp, path)
            rows.append(dict(trajectory=trajectory, split=split, steps=1001, reused=False, wall_seconds=time.monotonic() - began, bytes=path.stat().st_size))
        return rows
    finally:
        env.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--environment', required=True, choices=ENVIRONMENTS)
    p.add_argument('--variant', required=True, type=int, choices=range(1, 5))
    p.add_argument('--workers', type=int, default=20)
    a = p.parse_args()
    a.workers = min(a.workers, 16)
    environment, variant = (a.environment, a.variant)
    from experiments.variant_checks import check_variant
    check_variant(environment, variant)
    check = OUTPUT / 'topology_checks' / f'{environment}_variant_{variant}_button_checks.csv'
    with check.open(newline='') as stream:
        tested = list(csv.DictReader(stream))
    assert len(tested) == ENVIRONMENTS[environment][2] and all((r['effect_matches'] == '1' and r['pressed'] == '1' for r in tested))
    count = TRAJECTORIES[environment]
    total = count + count // 10
    root = dataset_path(environment, variant)
    root.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    done = 0
    with (root / 'collection.csv').open('a', newline='') as f, ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, mp_context=mp.get_context('spawn')) as pool:
        writer = None
        futures = [pool.submit(collect_group, (environment, variant, list(range(i, min(i + 10, total))))) for i in range(0, total, 10)]
        for future in as_completed(futures):
            rows = future.result()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerows(rows)
            f.flush()
            done += len(rows)
            if done % 100 == 0:
                print('COLLECTION', environment, variant, done, total, 'seconds', time.monotonic() - began, flush=True)
    summary = dict(complete=True, environment=environment, variant=variant, train_trajectories=count, validation_trajectories=count // 10, rows_per_trajectory=1001, train_rows=count * 1001, behavior='official ButtonPlanOracle', noise=0.1, noise_smoothing=0.5, p_random_action=0, gripper_always_closed=True, privileged_information_used_in_collection=True, privileged_information_available_to_deployment=False, workers=a.workers, wall_seconds=time.monotonic() - began)
    (root / 'collection_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('COLLECTION_COMPLETE', json.dumps(summary), flush=True)
if __name__ == '__main__':
    main()
