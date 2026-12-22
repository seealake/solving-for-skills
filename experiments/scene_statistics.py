import numpy as np
from experiments.scene_config import CFG

def holm(probabilities):
    p = np.asarray(probabilities)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adjusted.tolist()

def comparisons_from_arrays(arrays, replicates=None):
    methods = list(arrays)
    models, task_count, resets, _ = arrays['full'].shape
    tasks = range(task_count)
    rng = np.random.default_rng(CFG['analysis']['bootstrap_seed'])
    n = CFG['evaluation']['bootstrap_replicates'] if replicates is None else replicates
    bootstrap = {method: np.empty((n, 2)) for method in methods}
    chunk = CFG['analysis']['bootstrap_chunk_size']
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        b = hi - lo
        shared = rng.integers(models, size=(b, models))
        independent = rng.integers(models, size=(b, models))
        reset_ids = rng.integers(resets, size=(b, len(tasks), resets))
        task_ids = np.arange(len(tasks))
        for method in methods:
            model_ids = independent if method == 'lavl' else shared
            values = arrays[method][model_ids[:, :, None, None], task_ids[None, None, :, None], reset_ids[:, None, :, :]]
            bootstrap[method][lo:hi] = values.mean((1, 2, 3))
    comparisons = []
    alpha = (1 - CFG['analysis']['confidence']) / 2
    for family, alternatives in [('primary', CFG['analysis']['primary_methods'][1:]), ('mechanism', CFG['analysis']['mechanism_methods'])]:
        for metric, mi, sign, scale in [('success', 0, 1, 100.0), ('C_H', 1, -1, 1.0)]:
            group = []
            for method in alternatives:
                point = sign * scale * (arrays['full'][..., mi].mean() - arrays[method][..., mi].mean())
                draws = sign * scale * (bootstrap['full'][:, mi] - bootstrap[method][:, mi])
                low, high = np.quantile(draws, [alpha, 1 - alpha])
                p = (np.sum(np.abs(draws - point) >= abs(point)) + 1) / (n + 1)
                group.append(dict(family=family, metric=metric, reference='full', alternative=method, improvement=point, ci_low=low, ci_high=high, p_bootstrap=p, model_axis='independent' if method == 'lavl' else 'shared_actor', bootstrap_replicates=n))
            for r, p in zip(group, holm([r['p_bootstrap'] for r in group])):
                r['p_holm'] = p
            comparisons.extend(group)
    return comparisons
