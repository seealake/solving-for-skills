"""Public-data preparation and parameterized request interface for formal Scene."""
from collections import defaultdict
from collections import deque
from functools import lru_cache
import json
import re
import numpy as np
from experiments.scene_events import semantics, MASK, SCALE, NAMES, save_json
from experiments.scene_config import CFG, path, fold_is_validation, operation_tolerances
OUT = path('output')
RAW = path('raw_dataset')
METHODS = tuple(CFG['execution']['methods'])
MODEL_SEEDS = CFG['seeds']['models']
SEM = CFG['semantics']
EXEC = CFG['execution']
OPERATION_TOLERANCES = np.asarray(operation_tolerances(NAMES), np.float32)

def training_directory(kind, replica, development=False):
    return OUT / ('development/training' if development else 'training') / kind / f'replica_{replica}'

def option_caps():
    meta = json.loads((OUT / 'data/public_data_summary.json').read_text())
    return np.asarray(meta['option_horizons'], np.int32) + EXEC['handover_steps']

def seed(kind, replica, purpose, development=False):
    root = MODEL_SEEDS[kind][replica]
    purpose = CFG['seeds']['purposes'].get(purpose, purpose)
    return int(np.random.SeedSequence([CFG['seeds']['master'], root, purpose, int(development)]).generate_state(1)[0])

def inside(s):
    s = np.asarray(s)
    low, high = SEM['inside_cube_z']
    return (s[..., 2] > low) & (s[..., 2] < high) & (s[..., 1] < SEM['inside_cube_y_max'])

def goal_hit(s, g, tolerance=None):
    tolerance = CFG['environment']['success_tolerance'] if tolerance is None else tolerance
    s = np.asarray(s)
    g = np.asarray(g)
    return (np.linalg.norm(s[..., :3] - g[..., :3], axis=-1) <= tolerance) & np.all(s[..., 3:5] == g[..., 3:5], axis=-1) & np.all(np.abs(s[..., 5:7] - g[..., 5:7]) <= tolerance, axis=-1)

def observation_features(obs, sem, mean, std, beta):
    ob = np.asarray(obs, np.float32)
    s = np.asarray(sem, np.float32)
    return np.concatenate([(ob - mean) / std, s * SCALE, np.broadcast_to(np.asarray(beta, np.float32), (*s.shape[:-1], 3))], axis=-1).astype(np.float32)

def request_target(s, request):
    u = np.array(s, np.float32, copy=True)
    k = int(request['skill'])
    if k == 4:
        u[:3] = request['target']
    else:
        u[k + 3] = request['target']
    return u

def closing_targets(s, g, beta):
    """Vectorized version of the existing 65-point continuous closure search."""
    s = np.atleast_2d(s)
    g = np.broadcast_to(np.atleast_2d(g), s.shape)
    margin = SEM['goal_region_margin']
    bounds = SEM['drawer_bounds']
    low = np.maximum(bounds[0], g[:, 5] - margin)
    high = np.minimum(bounds[1], g[:, 5] + margin)
    qs = low[:, None] + (high - low)[:, None] * np.linspace(0.0, 1.0, SEM['closure_grid_points'])
    predicted = s[:, None, :3] + (qs - s[:, 5, None])[..., None] * np.asarray(beta)
    error = np.linalg.norm(predicted - g[:, None, :3], axis=-1)
    eligible = (error < margin) & (low <= high)[:, None]
    distance = np.where(eligible, np.abs(qs - g[:, 5, None]), np.inf)
    nearest = distance.min(axis=1, keepdims=True)
    ix = np.where(distance == nearest, error, np.inf).argmin(axis=1)
    valid = eligible.any(1) & inside(s) & inside(g)
    return (np.where(valid, qs[np.arange(len(s)), ix], g[:, 5]).astype(np.float32), valid)

def candidate_requests(s, g, support):
    """All shared legal local requests, without a solved path or useful mask.

    Support placements include intermediate locations even when they do not
    solve the final goal. The explicit planner chooses among the same requests.
    """
    s = np.atleast_2d(np.asarray(s, np.float32))
    g = np.atleast_2d(np.asarray(g, np.float32))
    beta = np.asarray(support['beta'], np.float32)
    centers = np.asarray([x['relative'] for x in support['centers']], np.float32)
    B = len(s)
    N = 9 + len(centers)
    kinds = np.array([0, 1, 2, 2, 2, 3, 3, 3, 4] + [4] * len(centers), np.int32)
    targets = np.broadcast_to(s[:, None, :], (B, N, 7)).copy()
    targets[:, 0, 3] = 1 - s[:, 3]
    targets[:, 1, 4] = 1 - s[:, 4]
    targets[:, 2, 5] = support['drawer_open']
    targets[:, 3, 5] = g[:, 5]
    closing, valid_closing = closing_targets(s, g, beta)
    targets[:, 4, 5] = closing
    targets[:, 5, 6], targets[:, 6, 6] = SEM['window_endpoints']
    targets[:, 7, 6] = g[:, 6]
    targets[:, 8, :3] = g[:, :3]
    targets[:, 9:, :3] = centers[None, :, :] + s[:, None, 5, None] * beta
    valid = np.ones((B, N), bool)
    valid[:, 2:5] = s[:, 3, None] > 0.5
    valid[:, 4] &= valid_closing
    valid[:, 5:8] = s[:, 4, None] > 0.5
    valid[:, 8] &= ~inside(g)
    valid[:, 9:] &= ((s[:, 3] > 0.5) & (s[:, 5] < SEM['drawer_open_threshold']))[:, None]
    for a, b in [(4, 3), (3, 2), (7, 5), (7, 6)]:
        valid[:, a] &= np.max(np.abs((targets[:, a] - targets[:, b]) * MASK[kinds[a]]), axis=1) > SEM['candidate_duplicate_tolerance']
    return (np.broadcast_to(kinds, (B, N)).copy(), targets, valid)

def action_features(s, k, u, support):
    """Given effect descriptions: local request, predicted change, and support."""
    s = np.asarray(s, np.float32)
    u = np.asarray(u, np.float32)
    k = np.asarray(k, np.int32)
    s = np.broadcast_to(s, u.shape)
    beta = np.asarray(support['beta'], np.float32)
    local = (u - s) * MASK[k]
    effect = local.copy()
    carried = (k == 2) & inside(s)
    effect[..., :3] += carried[..., None] * (u[..., 5] - s[..., 5])[..., None] * beta
    relative = u[..., :3] - s[..., 5, None] * beta
    centers = np.asarray([x['relative'] for x in support['centers']], np.float32)
    dist = np.sum((relative[..., None, :] - centers) ** 2, axis=-1)
    nearest = dist.argmin(-1)
    counts = np.asarray([x['count'] for x in support['centers']], np.float32)
    count = np.where((k == 4) & (np.sqrt(dist.min(-1)) < SEM['support_neighborhood']), counts[nearest], 0.0)
    return np.concatenate([np.eye(len(NAMES), dtype=np.float32)[k], local * SCALE, effect * SCALE, np.log1p(count)[..., None]], axis=-1).astype(np.float32)

def abstract_state(s, g, support):
    _, possible = closing_targets(s, g, support['beta'])
    cube = bool(possible[0]) if inside(s) and inside(g) else np.linalg.norm(s[:3] - g[:3]) < SEM['cube_goal_check']
    return (int(s[3]), int(s[4]), int(s[5] < SEM['drawer_open_threshold']), int(s[6] > SEM['window_open_threshold']), int(cube))

@lru_cache(maxsize=None)
def abstract_distance(start, goal, target_inside):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        state, distance = queue.popleft()
        if state == goal:
            return distance
        b0, b1, drawer, window, cube = state
        successors = [(1 - b0, b1, drawer, window, cube), (b0, 1 - b1, drawer, window, cube)]
        if b0:
            successors.append((b0, b1, 1 - drawer, window, cube))
        if b1:
            successors.append((b0, b1, drawer, 1 - window, cube))
        if not cube and (not target_inside or (drawer and b0)):
            successors.append((b0, b1, drawer, window, 1))
        for successor in successors:
            if successor not in seen:
                seen.add(successor)
                queue.append((successor, distance + 1))
    return None

def request_diagnostic(s, g, request, support):
    """Post-selection diagnostic only; never an input to the learned policy."""
    goal = (int(g[3]), int(g[4]), int(g[5] < SEM['drawer_open_threshold']), int(g[6] > SEM['window_open_threshold']), 1)
    start = abstract_state(s, g, support)
    before = abstract_distance(start, goal, bool(inside(g)))
    u = request_target(s, request)
    k = int(request['skill'])
    change = (u - s) * MASK[k]
    if k == NAMES.index('drawer') and inside(s):
        change[:3] = np.asarray(support['beta']) * (u[5] - s[5])
    predicted = s + change
    after = abstract_distance(abstract_state(predicted, g, support), goal, bool(inside(g)))
    return dict(abstract_distance_before=before, abstract_distance_after_predicted_effect=after, on_abstract_shortest_path=None if before in (None, 0) else after == before - 1, scope='given conditional effect model; continuous corrections separated')

def prepare():
    assert not (OUT / 'data/summary.json').exists(), 'Use a new directory for data preparation'
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'data'
    dest.mkdir(exist_ok=True)
    with np.load(RAW) as z:
        term = z['terminals'].astype(bool)
    with np.load(path('public_data')) as z:
        sem = z['semantics']
        obs = z['observations']
        action_dim = z['actions'].shape[-1]
        mean = z['mean']
        std = z['std']
    ends = np.flatnonzero(term)
    starts = np.r_[0, ends[:-1] + 1]
    assert len(ends) > 0 and len(obs) == len(term)
    episode = np.cumsum(np.r_[0, term[:-1]]).astype(np.int32)
    source_meta = json.loads(path('public_data_summary').read_text())
    save_json(dest / 'public_data_summary.json', source_meta)
    source_split = re.search('modulo (\\d+): (\\d+) validation', source_meta['split'])
    assert source_split and tuple(map(int, source_split.groups())) == (CFG['data']['fold_count'], CFG['data']['validation_fold']), 'Reuse requires source statistics fitted on the configured split'
    fitting = ~fold_is_validation(episode) & ~term
    assert np.allclose(obs[fitting].mean(0), mean, rtol=1e-06, atol=1e-06), 'Shared normalization does not match the configured split'
    assert np.allclose(np.maximum(obs[fitting].std(0), CFG['data']['normalization_std_floor']), std, rtol=1e-06, atol=1e-06), 'Rebuild shared statistics for this split'
    with np.load(path('phase_segments')) as z:
        phases = z['segments']
    parts = defaultdict(dict)
    for row in phases:
        start, end, k, phase, target, ep, subtype = map(int, row)
        key = (ep, k, target)
        assert phase not in parts[key], key
        parts[key][phase] = (start, end, subtype)
    macros = []
    excluded = defaultdict(int)
    for (ep, k, target), p in sorted(parts.items()):
        if 0 not in p or 1 not in p:
            excluded['missing_phase'] += 1
            continue
        start, hit, subtype = p[0]
        handoff_start, end, _ = p[1]
        assert hit == handoff_start and starts[ep] <= start < hit < end <= ends[ep]
        if sem[end, 2] > CFG['data']['maximum_goal_cube_height']:
            excluded['suspended_global_endpoint'] += 1
            continue
        macros.append((start, end, k, target, ep, subtype))
    macros = np.asarray(macros, np.int64)
    assert len(macros) > 0 and np.all(episode[macros[:, 0]] == episode[macros[:, 1]])
    valids = fold_is_validation(macros[:, 4])
    train = macros[~valids]
    valid = macros[valids]
    assert all((np.sum(train[:, 2] == k) >= CFG['data']['minimum_macros_per_skill'] for k in range(len(NAMES))))
    np.savez(dest / 'macros.npz', macros=macros, episode_starts=starts, episode_ends=ends)
    support = json.loads(path('support').read_text())
    save_json(dest / 'support.json', support)
    table_endpoints = sem[train[train[:, 5] == NAMES.index('cube'), 3], :3]
    center = np.median(table_endpoints, axis=0)
    medoid = table_endpoints[np.argmin(np.linalg.norm(table_endpoints - center, axis=1))]
    save_json(dest / 'probe_targets.json', dict(cube_table=medoid.tolist(), selection='observed training endpoint nearest the coordinatewise median', native_context_task=CFG['probes']['context_task']))
    save_json(dest / 'sources.json', dict(raw=str(RAW), public_data=str(path('public_data')), phase_segments=str(path('phase_segments')), fold_count=CFG['data']['fold_count'], validation_fold=CFG['data']['validation_fold']))
    n_validation = int(fold_is_validation(np.arange(len(ends))).sum())
    summary = dict(train_episodes=len(ends) - n_validation, validation_episodes=n_validation, observations=len(obs), observation_dim=obs.shape[-1], semantic_dim=sem.shape[-1], action_dim=action_dim, high_observation_dim=obs.shape[-1] + sem.shape[-1] + len(support['beta']), request_feature_dim=len(NAMES) + 2 * sem.shape[-1] + 1, train_macros=len(train), validation_macros=len(valid), max_macro_actions=int(np.max(macros[:, 1] - macros[:, 0])), macro_counts={str(k): int((train[:, 2] == k).sum()) for k in range(len(NAMES))}, excluded=dict(excluded), source_fields=['public observations', 'actions', 'trajectory boundaries'], targets='Actual observed local endpoints; no quantization of critic actions', global_goals='Observed completed manipulation/handover endpoints; only training trajectories for gradients')
    save_json(dest / 'summary.json', summary)
    return summary

class MacroData:

    def __init__(self, sampler_seed, validation=False):
        with np.load(path('public_data')) as z:
            self.obs = z['observations']
            self.sem = z['semantics']
            self.mean = z['mean']
            self.std = z['std']
        with np.load(OUT / 'data/macros.npz') as z:
            macros = z['macros']
            self.ep_ends = z['episode_ends']
        valids = fold_is_validation(macros[:, 4])
        self.macros = macros[valids if validation else ~valids]
        self.groups = [np.flatnonzero(self.macros[:, 5] == k) for k in np.unique(self.macros[:, 5])]
        assert min(map(len, self.groups)) > 0
        self.rng = np.random.default_rng(sampler_seed)
        self.support = json.loads((OUT / 'data/support.json').read_text())
        self.beta = np.asarray(self.support['beta'], np.float32)
        self.endpoints = np.unique(self.macros[:, 1])
        self.max_length = int(np.max(self.macros[:, 1] - self.macros[:, 0]))

    def sample_goals(self, rows, probabilities):
        current_probability, future_probability, random_probability = probabilities
        assert abs(sum(probabilities) - 1) < 1e-08
        rng = self.rng
        B = len(rows)
        goals = self.endpoints[rng.integers(len(self.endpoints), size=B)].copy()
        future = rng.random(B) < future_probability / (1 - current_probability)
        low = np.searchsorted(self.endpoints, rows[:, 1])
        high = np.searchsorted(self.endpoints, self.ep_ends[rows[:, 4]], side='right')
        assert np.all(high > low)
        future_rows = self.endpoints[low + (rng.random(B) * (high - low)).astype(int)]
        goals[future] = future_rows[future]
        current = rng.random(B) < current_probability
        goals[current] = rows[current, 0]
        return (self.sem[goals], goals)

    def sample(self, size=None, diagnostics=False):
        cfg = CFG['training']['iql']
        size = cfg['batch_size'] if size is None else size
        rng = self.rng
        sub = rng.integers(len(self.groups), size=size)
        indices = np.empty(size, np.int64)
        for k, bank in enumerate(self.groups):
            which = np.flatnonzero(sub == k)
            indices[which] = bank[rng.integers(len(bank), size=len(which))]
        rows = self.macros[indices]
        start = rows[:, 0]
        end = rows[:, 1]
        k = rows[:, 2].astype(np.int32)
        s = self.sem[start]
        u = self.sem[rows[:, 3]]
        vg, vg_idx = self.sample_goals(rows, cfg['value_goal_probabilities'])
        ag, ag_idx = self.sample_goals(rows, cfg['actor_goal_probabilities'])
        times = np.arange(self.max_length + 1)[None, :]
        ix = np.minimum(start[:, None] + times, end[:, None])
        matches = goal_hit(self.sem[ix], vg[:, None, :]) & (times <= (end - start)[:, None])
        reached = matches.any(1)
        duration = np.where(reached, matches.argmax(1), end - start)
        next_ix = start + duration
        discount = np.power(cfg['discount'], duration)
        kinds, targets, mask = candidate_requests(s, ag, self.support)
        kinds = np.concatenate([k[:, None], kinds], axis=1)
        targets = np.concatenate([u[:, None, :], targets], axis=1)
        mask = np.concatenate([np.ones((size, 1), bool), mask], axis=1)
        error = np.linalg.norm((targets - u[:, None, :]) * MASK[k[:, None]], axis=-1)
        tolerance = OPERATION_TOLERANCES[k]
        positives = (kinds == k[:, None]) & (error <= tolerance[:, None]) & mask
        assert positives[:, 0].all()
        actions = action_features(s, k, u, self.support)
        candidates = action_features(s[:, None, :], kinds, targets, self.support)
        result = dict(observations=observation_features(self.obs[start], s, self.mean, self.std, self.beta), next_observations=observation_features(self.obs[next_ix], self.sem[next_ix], self.mean, self.std, self.beta), value_goals=vg * SCALE, actor_goals=ag * SCALE, requests=actions, candidates=candidates, candidate_mask=mask, positive_mask=positives, actor_active=~goal_hit(s, ag), rewards=-(1 - discount) / (1 - cfg['discount']), discounts=discount, masks=(~reached).astype(np.float32))
        result = {key: np.asarray(value, np.float32) if value.dtype.kind == 'f' else value for key, value in result.items()}
        if diagnostics:
            return (result, dict(rows=rows, value_goal_rows=vg_idx, actor_goal_rows=ag_idx, next_rows=next_ix, durations=duration, goal_reached=reached))
        return result

def lavl_arrays(validation=False):
    """Filter whole original episodes, then apply official compact preprocessing."""
    with np.load(RAW) as z:
        obs = np.asarray(z['observations'], np.float32)
        act = np.asarray(z['actions'], np.float32)
        term = np.asarray(z['terminals'], bool)
    ep = np.cumsum(np.r_[0, term[:-1]]).astype(np.int32)
    valids = fold_is_validation(ep)
    keep = valids if validation else ~valids
    obs = obs[keep]
    act = act[keep]
    term = term[keep].astype(np.float32)
    assert term[-1] == 1 and int(term.sum()) == len(np.unique(ep[keep]))
    shifted = np.r_[term[1:], np.float32(1)]
    return dict(observations=obs, actions=np.clip(act, -1 + 1e-05, 1 - 1e-05), valids=1.0 - term, terminals=np.minimum(term + shifted, 1).astype(np.float32))
