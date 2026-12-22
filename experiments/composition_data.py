"""Construct composition tasks and event windows with paired trajectory splits."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.puzzle_execution import gf2_inverse
OUT = ROOT / 'results/composition'
SOURCE = ROOT / 'results/puzzle_data/puzzle_4x6'
MASTER = 20260929
N = 24
GAMMA = 0.999
PAIRS = np.random.default_rng(np.random.SeedSequence([MASTER, 31, 46])).permutation(N).reshape(12, 2)
PAIR_MASKS = [1 << int(a) | 1 << int(b) for a, b in PAIRS]

def seed(purpose, replica=0, *extra):
    return int(np.random.SeedSequence([MASTER, purpose, 46, replica, *extra]).generate_state(1)[0])

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)

def unpack(value):
    return (np.asarray(value, dtype=np.uint32)[..., None] >> np.arange(N, dtype=np.uint32) & 1).astype(np.float32)

def pack(value):
    return (np.asarray(value, dtype=np.uint32) * (np.uint32(1) << np.arange(N, dtype=np.uint32))).sum(axis=-1, dtype=np.uint32)

def decode_rows(obs):
    pairs = np.asarray(obs)[..., 19:].reshape(*obs.shape[:-1], N, 4)[..., :2]
    if not np.all(np.isfinite(obs)) or np.max(np.abs(pairs.sum(-1) - 1)) > 1e-05:
        raise ValueError('Invalid public observation')
    if np.any(np.abs(pairs[..., 0] - pairs[..., 1]) < 0.5):
        raise ValueError('Ambiguous public semantics')
    return pack(np.argmax(pairs, axis=-1))

def coordinates(masks, inverse):
    return pack(unpack(masks).astype(np.uint8) @ inverse.T & 1)

def forbidden(masks):
    masks = np.asarray(masks, dtype=np.uint32)
    out = np.zeros(masks.shape, dtype=bool)
    for p in PAIR_MASKS:
        out |= masks & p == p
    return out

def chunk_lengths(labels):
    partner = {int(a): int(b) for a, b in PAIRS for a, b in [(a, b), (b, a)]}
    lengths = []
    active = set()
    count = 0
    for label in labels:
        if count and (count == 6 or partner[int(label)] in active):
            lengths.append(count)
            active = set()
            count = 0
        active.add(int(label))
        count += 1
    if count:
        lengths.append(count)
    return lengths

def prepare():
    result = OUT / 'data/summary.json'
    if result.exists():
        print(result.read_text())
        return
    began = time.monotonic()
    data = OUT / 'data'
    data.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((SOURCE / 'data_description.json').read_text())
    raw_path = Path(manifest['dataset_path'])
    raw = np.load(raw_path)
    obs = raw['observations']
    actions = raw['actions']
    terminals = raw['terminals']
    assert obs.shape == (5005000, 115) and np.array_equal(np.flatnonzero(terminals), np.arange(1000, len(obs), 1001))
    roles = {k: [int(t['trajectory_id']) for t in v] for k, v in manifest['role_trajectories'].items()}
    folds = []
    for name in ('dictionary_0', 'dictionary_1'):
        counts = Counter()
        for t in roles[name]:
            b = decode_rows(obs[t * 1001:(t + 1) * 1001])
            d = b[:-1] ^ b[1:]
            counts.update(map(int, d[d != 0]))
        assert len(counts) == 24 and min(counts.values()) >= 100
        folds.append(counts)
    assert set(folds[0]) == set(folds[1])
    order = sorted(folds[0], key=lambda m: ''.join(map(str, unpack(m).astype(int))))
    prototypes = unpack(order).astype(np.uint8)
    inverse = gf2_inverse(prototypes.T)
    assert [''.join(map(str, p)) for p in prototypes] == manifest['prototype_bitstrings']
    np.savez(data / 'dictionary.npz', prototypes=prototypes, inverse=inverse)
    fit_ids = np.asarray(sorted(roles['fit']), np.int32)
    original_rows = (fit_ids[:, None] * 1001 + np.arange(1001)).reshape(-1)
    np.save(data / 'observations.npy', obs[original_rows])
    np.save(data / 'actions.npy', actions[original_rows])
    semantics = decode_rows(obs[original_rows])
    np.save(data / 'semantics.npy', semantics)
    del obs, actions, raw
    np.save(data / 'original_rows.npy', original_rows.astype(np.int32))
    np.save(data / 'effect_coordinates.npy', coordinates(semantics, inverse))
    remap = np.full(5000, -1, np.int32)
    remap[fit_ids] = np.arange(len(fit_ids))
    with np.load(SOURCE / 'fit_events.npz') as e:
        event = {k: e[k] for k in ('transition_index', 'window_start', 'trajectory_id', 'true_label', 'effect_offsets')}
    for k in ('transition_index', 'window_start'):
        event['original_' + k] = event[k].copy()
        event[k] = remap[event[k] // 1001] * 1001 + event[k] % 1001
    t = event['transition_index']
    labels = event['true_label']
    assert np.all(semantics[t] ^ semantics[t + 1] == pack(prototypes)[labels])
    assert len(np.unique(t)) == len(t)
    np.savez(data / 'events.npz', **event)
    patterns = {}
    train_pairs = set()
    clip_stats = {}
    chrono = np.argsort(t)
    ordered_t = t[chrono]
    for view in ('H', 'R'):
        starts = np.full(len(semantics), -1, np.int32)
        ends = starts.copy()
        clips = []
        lengths_all = []
        counts = Counter()
        coord = np.load(data / 'effect_coordinates.npy', mmap_mode='r')
        for idx, original in enumerate(fit_ids):
            lo, hi = (idx * 1001, idx * 1001 + 1000)
            ev = chrono[np.searchsorted(ordered_t, lo):np.searchsorted(ordered_t, hi)]
            lengths = chunk_lengths(labels[ev])
            if view == 'R':
                np.random.default_rng(np.random.SeedSequence([MASTER, 32, 46, int(original)])).shuffle(lengths)
            cursor = lo
            q = 0
            for length in lengths:
                chosen = ev[q:q + length]
                end = int(t[chosen[-1]]) + 1
                assert np.all(event['window_start'][chosen] >= cursor)
                starts[cursor:end] = cursor
                ends[cursor:end] = end
                clips.append((cursor, end, length, int(original)))
                sequence = np.concatenate(([cursor], t[chosen] + 1))
                vals = semantics[sequence]
                coords = coord[sequence]
                for i in range(len(sequence)):
                    for j in range(len(sequence)):
                        train_pairs.add((int(vals[i]), int(vals[j])))
                        if i < j:
                            m = int(coords[i] ^ coords[j])
                            counts[m] += 1
                            if view == 'H':
                                assert not forbidden(m)
                lengths_all.append(length)
                cursor = end
                q += length
            if cursor < hi:
                starts[cursor:hi] = cursor
                ends[cursor:hi] = hi
                clips.append((cursor, hi, 0, int(original)))
                assert np.all(semantics[cursor:hi + 1] == semantics[cursor])
                train_pairs.add((int(semantics[cursor]), int(semantics[cursor])))
            assert q == len(ev)
        valid = np.arange(len(semantics)) % 1001 != 1000
        assert np.all(starts[valid] >= 0) and np.all(ends[valid] > np.flatnonzero(valid))
        assert np.all(starts[~valid] == -1) and np.all(ends[~valid] == -1)
        np.save(data / f'{view}_start.npy', starts)
        np.save(data / f'{view}_end.npy', ends)
        np.save(data / f'{view}_clips.npy', np.asarray(clips, np.int32))
        patterns[view] = counts
        durations = np.asarray([b - a for a, b, _, _ in clips])
        clip_stats[view] = dict(event_clips=len(lengths_all), zero_event_clips=len(clips) - len(lengths_all), event_length_counts=dict(Counter(lengths_all)), action_duration_mean=float(durations.mean()), action_duration_quantiles=np.quantile(durations, [0, 0.25, 0.5, 0.75, 1]).tolist(), forbidden_pattern_occurrences=int(sum((v for m, v in counts.items() if forbidden(m)))), held_pair_occurrences=[int(counts[p]) for p in PAIR_MASKS])
    hc, rc = [np.load(data / f'{v}_clips.npy') for v in ('H', 'R')]
    for original in fit_ids:
        assert sorted(hc[hc[:, 3] == original, 2]) == sorted(rc[rc[:, 3] == original, 2])
    assert sum(hc[:, 1] - hc[:, 0]) == sum(rc[:, 1] - rc[:, 0]) == len(fit_ids) * 1000
    example = ROOT / 'examples/composition'
    tasks = json.loads((example / 'tasks.json').read_text())
    probes = json.loads((example / 'probes.json').read_text())
    task_meta = json.loads((example / 'construction.json').read_text())
    write_json(OUT / 'tasks/tasks.json', tasks)
    write_json(OUT / 'tasks/probes.json', probes)
    write_json(OUT / 'tasks/construction.json', task_meta)
    info = dict(dataset=str(raw_path), roles={k: len(v) for k, v in roles.items()}, fit_events=len(t), primitive_transitions=len(fit_ids) * 1000, pairs=PAIRS.tolist(), prototype_bitstrings=manifest['prototype_bitstrings'], dictionary_counts=[dict(c) for c in folds], guard_used_for_fitting=False, old_model_weights_loaded=False, clip_stats=clip_stats, original_terminal_semantics='OGBench data collection horizon truncation at 1000 actions; not physical failure', artificial_boundary_semantics='Observed endpoint and duration, semantic first-hit; bootstrap unless goal hit', shared_actor_windows_identical=True, prepare_seconds=time.monotonic() - began)
    write_json(result, info)
    print(json.dumps({k: info[k] for k in ('fit_events', 'primitive_transitions', 'clip_stats', 'prepare_seconds')}))

def first_hit(semantics, anchors, ends, goals, horizon=25):
    """First semantic hit including t=0 and the true clipped endpoint."""
    max_steps = np.minimum(horizon, ends - anchors)
    offsets = np.arange(horizon + 1)
    rows = anchors[:, None] + np.minimum(offsets[None], max_steps[:, None])
    hits = semantics[rows] == semantics[goals, None]
    success = hits.any(axis=1)
    steps = np.where(success, hits.argmax(axis=1), max_steps)
    return (anchors + steps, steps.astype(np.int32), success)

class ClipData:
    """Batches and a running audit of the actual real-data tensors delivered to losses."""

    def __init__(self, view='H', rng=None):
        self.view = view
        self.rng = rng or np.random.default_rng(0)
        d = OUT / 'data'
        self.obs = np.load(d / 'observations.npy', mmap_mode='r')
        self.actions = np.load(d / 'actions.npy', mmap_mode='r')
        self.sem = np.load(d / 'semantics.npy', mmap_mode='r')
        self.orig = np.load(d / 'original_rows.npy', mmap_mode='r')
        self.coord = np.load(d / 'effect_coordinates.npy', mmap_mode='r')
        self.start = np.load(d / f'{view}_start.npy', mmap_mode='r')
        self.end = np.load(d / f'{view}_end.npy', mmap_mode='r')
        with np.load(d / 'dictionary.npz') as x:
            self.prototypes = x['prototypes']
        with np.load(d / 'events.npz') as x:
            self.events = {k: x[k] for k in x}
        self.audit = Counter()

    def goal_rows(self, anchors, cur=0.2, future=0.5, geom=False):
        rng = self.rng
        end = self.end[anchors]
        start = self.start[anchors]
        size = len(anchors)
        random = start + (rng.random(size) * (end - start + 1)).astype(np.int32)
        if geom:
            traj = np.minimum(anchors + rng.geometric(1 - GAMMA, size=size), end)
        else:
            weight = rng.random(size)
            traj = np.round(np.minimum(anchors + 1, end) * weight + end * (1 - weight)).astype(np.int32)
        goal = np.where(rng.random(size) < future / (1 - cur), traj, random)
        return np.where(rng.random(size) < cur, anchors, goal).astype(np.int32)

    def audit_tensors(self, anchors, fields, batch):
        """fields maps each semantic/observation tensor to its actual cache rows."""
        orig = self.orig[anchors]
        assert np.all(self.end[anchors] > anchors) and np.all(self.orig[anchors + 1] == orig + 1)
        assert np.array_equal(batch['observations'], self.obs[anchors])
        for key, rows in fields.items():
            assert np.all(rows >= self.start[anchors]) and np.all(rows <= self.end[anchors]), key
            assert np.all(self.orig[rows] // 1001 == orig // 1001), key
            actual = batch[key]
            expected = self.obs[rows] if actual.shape[-1] == 115 else unpack(self.sem[rows])
            assert np.array_equal(actual, expected), key
            count = int(forbidden(self.coord[anchors] ^ self.coord[rows]).sum())
            if self.view == 'H' and count:
                raise ValueError('Forbidden actual supervision: ' + key)
            self.audit[key + '_pairs'] += len(rows)
            self.audit[key + '_forbidden_pairs'] += count
        self.audit['batches'] += 1
        self.audit['examples'] += len(anchors)

    def sample(self, kind, size):
        rng = self.rng
        e = self.events
        if kind in ('actor', 'iql'):
            labels = rng.integers(N, size=size)
            offsets = e['effect_offsets']
            idx = offsets[labels] + (rng.random(size) * (offsets[labels + 1] - offsets[labels])).astype(np.int32)
            start, endpoint = (e['window_start'][idx], e['transition_index'][idx] + 1)
            assert np.array_equal(labels, e['true_label'][idx])
            if kind == 'actor':
                anchors = start + (rng.random(size) * (endpoint - start)).astype(np.int32)
                batch = dict(observations=self.obs[anchors], actions=self.actions[anchors], effects=self.prototypes[labels].astype(np.float32))
                assert np.all(start >= self.start[anchors]) and np.all(endpoint <= self.end[anchors])
                assert np.array_equal(pack(batch['effects']), self.sem[endpoint] ^ self.sem[anchors])
                self.audit['batches'] += 1
                self.audit['examples'] += size
                self.audit['local_forbidden_pairs'] += int(forbidden(self.coord[anchors] ^ self.coord[endpoint]).sum())
                return batch
            anchors = start
            goals = self.goal_rows(anchors)
            actor_goals = self.goal_rows(anchors, cur=0.0, future=0.5, geom=True)
            hit_start = self.sem[anchors] == self.sem[goals]
            hit_end = self.sem[endpoint] == self.sem[goals]
            steps = np.where(hit_start, 0, endpoint - anchors).astype(np.int32)
            nxt = np.where(hit_start, anchors, endpoint)
            batch = dict(observations=self.obs[anchors], effects=self.prototypes[labels].astype(np.float32), labels=labels, value_goals=unpack(self.sem[goals]), actor_goals=unpack(self.sem[actor_goals]), next_observations=self.obs[nxt], rewards=(-(1 - GAMMA ** steps) / (1 - GAMMA)).astype(np.float32), masks=(~(hit_start | hit_end)).astype(np.float32), discounts=(GAMMA ** steps).astype(np.float32))
            self.audit_tensors(anchors, dict(value_goals=goals, actor_goals=actor_goals, next_observations=nxt), batch)
            assert np.all(endpoint <= self.end[anchors])
            assert np.array_equal(pack(batch['effects']), self.sem[endpoint] ^ self.sem[anchors])
            self.audit['macro_duration_sum'] += int(steps.sum())
            self.audit['semantic_hits'] += int((hit_start | hit_end).sum())
            return batch
        assert kind == 'sharsa'
        uniform = rng.integers(len(self.sem) // 1001 * 1000, size=size)
        anchors = uniform // 1000 * 1001 + uniform % 1000
        goals = self.goal_rows(anchors)
        ag = self.goal_rows(anchors, cur=0.0, future=0.5, geom=True)
        nxt, steps, hit = first_hit(self.sem, anchors, self.end[anchors], goals)
        anxt, _, _ = first_hit(self.sem, anchors, self.end[anchors], ag)
        low = np.minimum(anchors + 25, self.end[anchors])
        batch = dict(observations=self.obs[anchors], actions=self.actions[anchors], high_value_goals=unpack(self.sem[goals]), high_value_actions=unpack(self.sem[nxt]), high_value_next_observations=self.obs[nxt], high_value_subgoal_steps=steps, high_value_rewards=(GAMMA ** steps * hit).astype(np.float32), high_value_masks=(~hit).astype(np.float32), high_actor_goals=unpack(self.sem[ag]), high_actor_actions=unpack(self.sem[anxt]), low_actor_goals=unpack(self.sem[low]))
        self.audit_tensors(anchors, dict(high_value_goals=goals, high_value_actions=nxt, high_value_next_observations=nxt, high_actor_goals=ag, high_actor_actions=anxt, low_actor_goals=low), batch)
        self.audit['semantic_hits'] += int(hit.sum())
        self.audit['zero_duration_hits'] += int((steps == 0).sum())
        self.audit['artificial_clipped_nonhits'] += int(((steps < 25) & ~hit).sum())
        return batch
if __name__ == '__main__':
    prepare()
