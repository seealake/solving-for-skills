"""Plan Scene requests using the native position tolerance before relocking."""
import numpy as np
from experiments.scene_data import SEM, inside, closing_targets, goal_hit

def full_plan(s, g, support, point=False):
    """Shared search; point=True changes only continuous target selection."""
    from collections import deque
    positions = s.copy()
    positions[3:5] = g[3:5]
    if goal_hit(positions, g):
        for k in (0, 1):
            if s[k + 3] != g[k + 3]:
                return dict(skill=k, target=float(g[k + 3]))
        return None
    beta = np.asarray(support['beta'])
    is_inside = bool(inside(s))
    target_inside = bool(inside(g))
    error = np.linalg.norm(s[:3] + beta * (g[5] - s[5]) - g[:3])
    if point:
        qclose = float(g[5]) if is_inside and target_inside and (error < SEM['goal_region_margin']) else None
    else:
        values, valid = closing_targets(s, g, beta)
        qclose = float(values[0]) if valid[0] else None
    cube_ok = np.linalg.norm(s[:3] - g[:3]) < SEM['cube_goal_check']
    composed = qclose is not None if is_inside and target_inside else cube_ok
    dgoal = int(g[5] < SEM['drawer_open_threshold'])
    wgoal = int(g[6] > SEM['window_open_threshold'])
    d = int(s[5] < SEM['drawer_open_threshold'])
    w = int(s[6] > SEM['window_open_threshold'])
    start = (int(s[3]), int(s[4]), d, w, int(composed))
    goal = (int(g[3]), int(g[4]), dgoal, wgoal, 1)
    desired_drawer = qclose if qclose is not None else float(g[5])
    if (d, w, int(composed)) == (dgoal, wgoal, 1):
        if is_inside and target_inside and (not cube_ok) and (qclose is not None):
            return dict(skill=0, target=1.0) if s[3] < 0.5 else dict(skill=2, target=qclose)
        for k, col, target in [(2, 5, desired_drawer), (3, 6, float(g[6]))]:
            if abs(s[col] - target) > SEM['mechanism_goal_check']:
                return dict(skill=k - 2, target=1.0) if s[k + 1] < 0.5 else dict(skill=k, target=target)
        if not cube_ok and (not (is_inside and qclose is not None)):
            return dict(skill=4, target=g[:3].copy())
        if start == goal:
            return None

    def successors(v):
        b0, b1, dd, ww, c = v
        yield ((1 - b0, b1, dd, ww, c), (0, float(1 - b0)))
        yield ((b0, 1 - b1, dd, ww, c), (1, float(1 - b1)))
        if b0:
            yield ((b0, b1, 1 - dd, ww, c), (2, float(support['drawer_open']) if not dd else desired_drawer))
        if b1:
            yield ((b0, b1, dd, 1 - ww, c), (3, SEM['window_endpoints'][1 - ww]))
        if not c and (not target_inside or (dd and b0)):
            yield ((b0, b1, dd, ww, 1), (4, None))
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        v, path = queue.popleft()
        if v == goal:
            k, u = path[0]
            request = dict(skill=k, target=u)
            if k == 4:
                if not target_inside:
                    request['target'] = g[:3].copy()
                elif point:
                    request['target'] = g[:3] - beta * g[5] + beta * s[5]
                else:
                    centers = np.asarray([c['relative'] for c in support['centers']])
                    states = np.broadcast_to(s, (len(centers), len(s))).copy()
                    states[:, :3] = centers + beta * s[5]
                    qs, valid = closing_targets(states, np.broadcast_to(g, states.shape), beta)
                    if not valid.any():
                        return None
                    err = np.linalg.norm(centers + qs[:, None] * beta - g[:3], axis=-1)
                    weights = SEM['placement_score_weights']
                    scores = np.log1p([c['count'] for c in support['centers']]) - weights['drawer_error'] * np.abs(qs - g[5]) - weights['cube_error'] * err
                    best = int(np.argmax(np.where(valid, scores, -np.inf)))
                    request.update(target=states[best, :3], planned_drawer=float(qs[best]), support_count=support['centers'][best]['count'], predicted_final_error=float(err[best]))
            return request
        for vv, action in successors(v):
            if vv not in seen:
                seen.add(vv)
                queue.append((vv, path + [action]))
    return None
