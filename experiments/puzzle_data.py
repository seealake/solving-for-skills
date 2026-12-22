"""Recover Puzzle effects and event windows from the published trajectory split."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def extract_events(bits, start, horizon):
    """Find changes within one trajectory and include each triggering action."""
    delta = bits[1:] ^ bits[:-1]
    local = np.flatnonzero(np.any(delta, axis=-1))
    transitions = start + local
    previous = np.r_[start - 1, transitions[:-1]][:len(transitions)]
    return dict(transition_index=transitions,
                window_start=np.maximum(previous + 1, transitions - horizon + 1),
                gap=transitions - previous, effects=delta[local])


def prepare(environment):
    from experiments.puzzle_skill_iql import decode
    from experiments.puzzle_execution import gf2_inverse
    example = ROOT / 'examples/puzzle_data' / environment
    description = json.loads((example / 'data_description.json').read_text())
    source = ROOT / description['dataset_path']
    n = description['effect_dim']
    with np.load(source, allow_pickle=False) as data:
        observations, actions, terminals = (data[k] for k in ('observations', 'actions', 'terminals'))
    ends = np.flatnonzero(terminals)
    starts = np.r_[0, ends[:-1] + 1]
    assert len(observations) == len(actions) == len(terminals)
    assert len(ends) == sum(description['role_trajectory_counts'].values())
    assert terminals[-1] and np.all(ends - starts == 1000)
    role_counts, role_events = {}, {}
    assigned = []
    for role, records in description['role_trajectories'].items():
        counts = Counter()
        events = []
        assert len(records) == description['role_trajectory_counts'][role]
        for record in records:
            ep = record['trajectory_id']
            assigned.append(ep)
            assert (int(starts[ep]), int(ends[ep])) == (record['start'], record['terminal'])
            bits = decode(observations[starts[ep]:ends[ep] + 1], n)
            event = extract_events(bits, int(starts[ep]), description['option_horizon'])
            assert len(event['transition_index']) == record['event_count']
            event['trajectory_id'] = np.full(len(event['transition_index']), ep, np.int32)
            counts.update(map(tuple, event['effects'].tolist()))
            events.append(event)
        role_counts[role] = counts
        role_events[role] = {key: np.concatenate([event[key] for event in events])
                             for key in events[0]}
        assert sum(counts.values()) == description['role_event_counts'][role]
        assert min(counts.values()) >= description['count_thresholds'][role]
    assert sorted(assigned) == list(range(len(ends)))
    vocabulary = set(role_counts['dictionary_0'])
    assert vocabulary == set(role_counts['dictionary_1'])
    assert all(set(counts) == vocabulary for counts in role_counts.values())
    effects = np.asarray(sorted(vocabulary), np.uint8)
    assert effects.shape == (n, n)
    inverse = gf2_inverse(effects.T)
    dictionary = dict(prototypes=effects, effect_matrix=effects.T, inverse=inverse)
    with np.load(example / 'effect_dictionary.npz') as published:
        for key, value in dictionary.items():
            np.testing.assert_array_equal(value, published[key])
    effect_ids = {tuple(effect): j for j, effect in enumerate(effects.tolist())}
    for role, events in role_events.items():
        events['true_label'] = np.asarray([effect_ids[tuple(e)] for e in events['effects'].tolist()], np.int16)
        counts = np.bincount(events['true_label'], minlength=n)
        np.testing.assert_array_equal(counts, description['per_effect_counts'][role])
    design = [role_events[role] for role in ('dictionary_0', 'dictionary_1', 'fit')]
    design_labels = np.concatenate([events['true_label'] for events in design])
    design_gaps = np.concatenate([events['gap'] for events in design])
    coverage = [float(np.mean(design_gaps[design_labels == j] <= description['option_horizon']))
                for j in range(n)]
    assert min(coverage) >= 0.995
    rebuilt = {}
    for name in ('fit_events.npz', 'heldout_events.npz'):
        with np.load(example / name) as published:
            arrays = {key: published[key] for key in published.files}
        role = 'fit' if name.startswith('fit') else 'guard'
        events = role_events[role]
        order = np.argsort(events['transition_index'])
        ordered_transitions = events['transition_index'][order]
        np.testing.assert_array_equal(ordered_transitions, np.sort(arrays['transition_index']))
        # Published indices retain the original training order and control labels.
        positions = order[np.searchsorted(ordered_transitions, arrays['transition_index'])]
        for key in ('transition_index', 'window_start', 'trajectory_id', 'true_label', 'gap'):
            recovered = events[key][positions].astype(arrays[key].dtype)
            np.testing.assert_array_equal(recovered, arrays[key])
            arrays[key] = recovered
        if role == 'fit':
            counts = np.bincount(arrays['true_label'], minlength=n)
            np.testing.assert_array_equal(arrays['effect_offsets'], np.r_[0, counts.cumsum()])
            np.testing.assert_array_equal(arrays['true_label'], np.repeat(np.arange(n), counts))
            np.testing.assert_array_equal(np.bincount(arrays['random_label'], minlength=n), counts)
            assert np.all(arrays['random_label'] != arrays['true_label'])
        rebuilt[name] = arrays
    target = ROOT / 'results/puzzle_data' / environment
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / 'effect_dictionary.npz', **dictionary)
    for name, arrays in rebuilt.items():
        np.savez_compressed(target / name, **arrays)
    description['dataset_path'] = str(source.resolve())
    (target / 'data_description.json').write_text(json.dumps(description, indent=2) + '\n')
    shutil.copytree(ROOT / 'examples/puzzle_evaluation', ROOT / 'results/puzzle_evaluation', dirs_exist_ok=True)
    return {'environment': environment, 'trajectories': len(ends), 'effects': n,
            'fit_events': description['role_event_counts']['fit'],
            'heldout_events': description['role_event_counts']['guard'],
            'minimum_event_gap_coverage': min(coverage),
            'dictionary_and_windows_reconstructed': True}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--environment', choices=['puzzle_4x5', 'puzzle_4x6'], required=True)
    print(json.dumps(prepare(p.parse_args().environment)))
