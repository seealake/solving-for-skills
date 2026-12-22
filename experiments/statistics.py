"""Crossed resampling over models, tasks and resets with Holm correction."""
import numpy as np

def holm(pvalues):
    p = np.asarray(pvalues, float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid p values')
    order = np.argsort(p, kind='stable')
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out

def crossed_difference(full, control, *, panel, shared_model, rng, replicates=20000):
    a = np.asarray(full, float)
    b = np.asarray(control, float)
    if a.shape != b.shape or a.ndim != 3 or (not np.isfinite(a).all()) or (not np.isfinite(b).all()):
        raise ValueError('Complete finite model/task/reset arrays of identical shape required')
    models, tasks, resets = a.shape
    if panel == 'official':
        if tasks != 5:
            raise ValueError('Official panel must contain all five fixed tasks')
    elif panel == 'new_targets':
        if tasks != 120:
            raise ValueError('New panel must contain six ordered strata of twenty tasks')
    elif panel == 'stratum':
        if tasks != 20:
            raise ValueError('A residual stratum must contain twenty tasks')
    else:
        raise ValueError(panel)
    samples = []
    for start in range(0, replicates, 64):
        count = min(64, replicates - start)
        ma = rng.integers(models, size=(count, models))
        mb = ma if shared_model else rng.integers(models, size=(count, models))
        if panel == 'official':
            tt = np.broadcast_to(np.arange(tasks), (count, tasks))
        elif panel == 'new_targets':
            tt = (rng.integers(20, size=(count, 6, 20)) + np.arange(6)[None, :, None] * 20).reshape(count, 120)
        else:
            tt = rng.integers(tasks, size=(count, tasks))
        rr = rng.integers(resets, size=(count, tasks, resets))

        def sampled_mean(values, model_indices):
            weights = (model_indices[:, :, None] == np.arange(models)[None, None, :]).sum(axis=1).astype(float)
            means = (weights @ values.reshape(models, -1)).reshape(count, tasks, resets) / models
            return means[np.arange(count)[:, None, None], tt[:, :, None], rr].mean(axis=(1, 2))
        av = sampled_mean(a, ma)
        bv = sampled_mean(b, mb)
        samples.extend(av - bv)
    return (float(a.mean() - b.mean()), np.asarray(samples))

def inference(estimate, samples, boundary=0.0):
    samples = np.asarray(samples, float)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    degenerate = bool(np.ptp(samples) <= 1e-15)
    tail = int(np.count_nonzero(samples - estimate >= estimate - boundary))
    p = 1.0 if degenerate else (1 + tail) / (len(samples) + 1)
    return dict(estimate=float(estimate), ci95_low=float(lo), ci95_high=float(hi), p_value=p, degenerate=degenerate, tail_count=tail, bootstrap_replicates=len(samples), monte_carlo_resolution=1 / (len(samples) + 1))
