from collections import Counter
from pathlib import Path
import json
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/scene_events'
NAMES = ['button0', 'button1', 'drawer', 'window', 'cube']
MASK = np.array([[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1], [1, 1, 1, 0, 0, 0, 0]], dtype=np.float32)
SCALE = np.array([10, 10, 10, 1, 1, 10, 10], dtype=np.float32)

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def semantics(obs):
    o = np.asarray(obs)
    return np.concatenate([o[..., 19:22] / 10 + np.array([0.425, 0, 0]), np.argmax(o[..., 28:30], axis=-1)[..., None], np.argmax(o[..., 32:34], axis=-1)[..., None], o[..., 36:37] / 18, o[..., 38:39] / 15], axis=-1).astype(np.float32)

def intervals(indices, gap):
    if not len(indices):
        return []
    cuts = np.flatnonzero(np.diff(indices) > gap) + 1
    return [(int(a[0]), int(a[-1]) + 1) for a in np.split(indices, cuts)]

def prepare_scene(dataset):
    d = OUT / dataset
    d.mkdir(parents=True, exist_ok=True)
    src = Path('datasets') / (dataset + '.npz')
    with np.load(src) as z:
        obs = z['observations']
        acts = z['actions']
        term = z['terminals']
    sem = semantics(obs)
    ends = np.flatnonzero(term)
    starts = np.r_[0, ends[:-1] + 1]
    segments = []
    carry = []
    lock_moves = Counter()
    for ep, (lo, hi) in enumerate(zip(starts, ends)):
        s = sem[lo:hi + 1]
        diff = np.diff(s, axis=0)
        dq = diff[:, 5]
        dc = diff[:, :3]
        co = (np.abs(dq) > 0.001) & (np.linalg.norm(dc, axis=1) > 0.001)
        if ep % 10 != 0 and co.any():
            carry.append(np.c_[dq[co], dc[co]])
        ev = []
        for k, col in [(0, 3), (1, 4)]:
            for t in np.flatnonzero(diff[:, col] != 0):
                ev.append([max(0, int(t) - 45), min(len(s) - 1, int(t) + 13), k, int(t), int(t) + 1])
        for k, col in [(2, 5), (3, 6)]:
            moving = np.flatnonzero(np.abs(diff[:, col]) > 0.0005)
            for a, b in intervals(moving, 8):
                end = min(len(s) - 1, b + 8)
                if abs(s[end, col] - s[a, col]) < 0.06:
                    continue
                if end - b < 5 or np.max(np.abs(diff[b:end, col]), initial=0) > 0.001:
                    continue
                ev.append([max(0, a - 50), end, k, a, b])
                lock_moves[f'{NAMES[k]}_lock_{int(s[a, k + 1])}'] += 1
        moving = (np.linalg.norm(dc, axis=1) > 0.0008) & (np.abs(dq) < 0.0005)
        for a, b in intervals(np.flatnonzero(moving), 18):
            end = min(len(s) - 1, b + 12)
            if np.linalg.norm(s[end, :3] - s[a, :3]) < 0.06:
                continue
            if abs(s[end, 5] - s[a, 5]) > 0.02:
                continue
            if end - b < 5 or np.max(np.linalg.norm(diff[b:end, :3], axis=1), initial=0) > 0.001:
                continue
            if s[end, 2] > 0.11:
                continue
            if obs[lo + end, 18] > 0.15:
                continue
            ev.append([max(0, a - 50), end, 4, a, b])
        for start, end, k, a, b in ev:
            previous = [e[4] + 3 for e in ev if e[2] != k and e[4] < a]
            if previous:
                start = max(start, max(previous))
            if end - start < 3:
                continue
            segments.append([int(lo + start), int(lo + end), k, ep, int(lo + a), int(lo + b)])
    seg = np.array(segments, dtype=np.int64)
    assert len(seg) and np.all(seg[:, 1] > seg[:, 0])
    ep_id = np.cumsum(np.r_[0, term[:-1]]).astype(int)
    assert np.all(ep_id[seg[:, 0]] == ep_id[seg[:, 1]])
    train = seg[seg[:, 3] % 10 != 0]
    valid = seg[seg[:, 3] % 10 == 0]
    idx = np.flatnonzero((ep_id % 10 != 0) & ~term)
    mean = obs[idx].mean(0)
    std = np.maximum(obs[idx].std(0), 0.05)
    c = np.concatenate(carry)
    beta = np.sum(c[:, 0, None] * c[:, 1:], axis=0) / np.sum(c[:, 0] ** 2)
    beta_robust = np.median(c[:, 1:] / c[:, 0, None], axis=0)
    coupling_rmse = np.sqrt(np.mean((c[:, 1:] - c[:, 0, None] * beta_robust) ** 2, axis=0))
    cube_train = train[train[:, 2] == 4]
    cube_end = sem[cube_train[:, 1], :3]
    in_like = cube_end[:, 2] > 0.045
    durations = {NAMES[k]: np.quantile(train[train[:, 2] == k, 1] - train[train[:, 2] == k, 0], [0.5, 0.9, 0.99]).tolist() for k in range(5)}
    horizons = [int(np.ceil(durations[n][-1] * 1.25)) for n in NAMES]
    summary = dict(dataset=dataset, episodes=len(ends), rows=len(obs), train_segments={NAMES[k]: int((train[:, 2] == k).sum()) for k in range(5)}, validation_segments={NAMES[k]: int((valid[:, 2] == k).sum()) for k in range(5)}, train_cube_insertion_segments=int(in_like.sum()), train_cube_table_segments=int((~in_like).sum()), duration_quantiles=durations, option_horizons=horizons, coupling_samples=len(c), drawer_cube_beta_ls=beta.tolist(), drawer_cube_beta=beta_robust.tolist(), coupling_rmse=coupling_rmse.tolist(), successful_motion_lock_contexts=dict(lock_moves), insertion_target_median=np.median(cube_end[in_like], axis=0).tolist() if in_like.any() else None, split='episode index modulo 10: 0 validation, 1-9 training', training_fields=['observations', 'actions', 'terminals'])
    np.savez(d / 'data.npz', observations=obs, actions=acts, semantics=sem, segments=seg, mean=mean, std=std)
    save_json(d / 'data_summary.json', summary)
    print(json.dumps(summary), flush=True)
