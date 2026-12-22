import numpy as np
from experiments.composition_data import seed

def bootstrap_difference(a, b, *, shared_models, replicates=20000, purpose=101):
    """Input axes: model, paired-effect-block, length, reset, endpoint.

    Resample block IDs jointly across lengths; reset indices are shared between
    compared methods and across model draws. Distinct SHARSA models are sampled
    independently, whereas shared actor and H/R model axes stay paired.
    """
    assert a.shape == b.shape and a.shape[:4] == (8, 12, 2, 20)
    rng = np.random.default_rng(seed(purpose))
    draws = np.empty((replicates, 2))
    for t in range(replicates):
        am = rng.integers(8, size=8)
        bm = am if shared_models else rng.integers(8, size=8)
        blocks = rng.integers(12, size=12)
        resets = rng.integers(20, size=(12, 2, 20))
        av = a[am][:, blocks]
        bv = b[bm][:, blocks]
        index = np.broadcast_to(resets[None, ..., None], av.shape)
        draws[t] = (np.take_along_axis(av, index, 3) - np.take_along_axis(bv, index, 3)).mean((0, 1, 2, 3))
    estimate = (a - b).mean((0, 1, 2, 3))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    p = np.minimum(1.0, 2 * np.minimum((np.count_nonzero(draws <= 0, axis=0) + 1) / (replicates + 1), (np.count_nonzero(draws >= 0, axis=0) + 1) / (replicates + 1)))
    return dict(estimate=estimate.tolist(), interval_95_lower=lo.tolist(), interval_95_upper=hi.tolist(), bootstrap_sign_tail_p=p.tolist(), replicates=replicates, shared_model_axis=shared_models)
