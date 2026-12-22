from collections import Counter
from pathlib import Path
import json
import numpy as np
from experiments.scene_events import ROOT, OUT as PILOT, NAMES, MASK, SCALE, save_json
OUT = ROOT / 'results/scene_segments'

def prepare():
    z = np.load(PILOT / 'scene-play-v0/data.npz')
    obs = z['observations']
    sem = z['semantics']
    seg = z['segments']
    meta = json.loads((PILOT / 'scene-play-v0/data_summary.json').read_text())
    beta = np.array(meta['drawer_cube_beta'])
    train = seg[(seg[:, 3] % 10 != 0) & (seg[:, 2] == 4)]
    s = sem[train[:, 1]]
    m = (s[:, 2] > 0.045) & (s[:, 2] < 0.1) & (s[:, 1] < -0.15) & (s[:, 5] < -0.1)
    endpoints = s[m]
    relative = endpoints[:, :3] - endpoints[:, 5, None] * beta
    bins = np.round(relative / 0.01).astype(int)
    counts = Counter(map(tuple, bins))
    centers = []
    for key, count in sorted(counts.items()):
        if count < 3:
            continue
        sel = np.all(bins == key, axis=1)
        centers.append(dict(relative=np.median(relative[sel], axis=0).tolist(), count=count, drawer=float(np.median(endpoints[sel, 5]))))
    assert centers
    support = dict(beta=beta.tolist(), centers=centers, placement_samples=len(endpoints), drawer_open=float(np.median(endpoints[:, 5])), public_fields_only=True, training_episodes='id modulo 10 != 0', minimum_bin_count=3, bin_width_m=0.01)
    save_json(OUT / 'support.json', support)
    with np.load('datasets/scene-play-v0.npz') as raw:
        term = raw['terminals']
    ends = np.flatnonzero(term)
    phase_segments = []
    diagnostics = []
    ez = obs[:, 14] / 10
    clear = (ez >= 0.18) & (obs[:, 18] < 0.15) & (obs[:, 17] < 0.9)
    for ep in range(len(ends)):
        local = sorted(seg[seg[:, 3] == ep], key=lambda q: q[4])
        previous_clear = 0
        for start, end, k, _, a, b in local:
            k = int(k)
            target = sem[end]
            indices = np.arange(a, end + 1)
            err = np.linalg.norm((sem[indices] - target) * MASK[k], axis=1)
            tol = 0.02 if k == 4 else 0.012 if k >= 2 else 0.001
            matches = np.flatnonzero(err <= tol)
            if not len(matches):
                continue
            hit = int(indices[matches[0]])
            following = [int(q[4]) for q in local if q[4] > b and q[2] != k]
            limit = min(int(ends[ep]), int(end) + 60, min(following) if following else int(ends[ep]))
            finish = None
            for t in range(hit + 1, max(hit + 1, limit - 2)):
                if clear[t:t + 3].all() and np.max(np.linalg.norm((sem[t:t + 3] - target) * MASK[k], axis=1)) < max(tol, 0.025):
                    finish = t + 2
                    break
            subtype = 5 if k == 4 and target[2] > 0.045 and (target[1] < -0.15) else k
            start = max(int(start), previous_clear)
            if hit - start >= 3:
                phase_segments.append([start, hit, k, 0, int(end), ep, subtype])
            if finish is not None:
                if finish - hit >= 2:
                    phase_segments.append([hit, finish, k, 1, int(end), ep, subtype])
                previous_clear = finish
            diagnostics.append(dict(skill=k, subtype=subtype, episode=ep, hit=hit, clear=finish, start=start, end=int(end)))
    phases = np.array(phase_segments, dtype=np.int64)
    assert len(phases)
    np.savez(OUT / 'phase_segments.npz', segments=phases)
    summary = dict(total_segments=len(phases), train_counts={}, validation_counts={}, hit_to_clear_median={}, clear_fraction={})
    for st in range(6):
        for ph in range(2):
            key = f'{st}:{ph}'
            summary['train_counts'][key] = int(((phases[:, 6] == st) & (phases[:, 3] == ph) & (phases[:, 5] % 10 != 0)).sum())
            summary['validation_counts'][key] = int(((phases[:, 6] == st) & (phases[:, 3] == ph) & (phases[:, 5] % 10 == 0)).sum())
        rows = [x for x in diagnostics if x['subtype'] == st]
        okay = [x for x in rows if x['clear'] is not None]
        summary['clear_fraction'][str(st)] = len(okay) / len(rows)
        summary['hit_to_clear_median'][str(st)] = float(np.median([x['clear'] - x['hit'] for x in okay])) if okay else None
    save_json(OUT / 'phase_data_summary.json', summary)
    print(json.dumps({'support': support, 'phases': summary}), flush=True)
