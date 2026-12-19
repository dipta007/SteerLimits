"""Paired bootstrap intervals (paper Appendix A): 10,000 draws, seed 0, 2.5th and 97.5th percentiles."""

import numpy as np

N_BOOT = 10_000


def _counts(idx, size):
    """(draws, size) multiplicities of indices drawn with replacement."""
    b = len(idx)
    return np.bincount((idx + size * np.arange(b)[:, None]).ravel(), minlength=b * size).reshape(b, size)


def _interval(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def prompt_bootstrap(x, y, seed=0):
    """Mean of x minus mean of y over paired prompts, with its interval."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(N_BOOT, len(x)))
    return float(x.mean() - y.mean()), _interval(x[idx].mean(1) - y[idx].mean(1))


def set_bootstrap(Y, subset=False, seed=0):
    """Mean of a (sets, prompts) array, with an interval that resamples sets and prompts.

    Every set shares one prompt draw. With `subset`, each set was judged on its own positions, so
    each set resamples its own positions instead (a set drawn twice reuses its draw). Pass
    per-answer differences between two arms for a paired contrast; the fixed seed shares the
    resamples across arms.
    """
    Y = np.asarray(Y, dtype=float)
    S, P = Y.shape
    rng = np.random.default_rng(seed)
    if subset:
        W = _counts(rng.integers(0, S, (N_BOOT, S)), S)
        U = np.stack([_counts(rng.integers(0, P, (N_BOOT, P)), P).astype(np.uint8) for _ in range(S)], 1)
        draws = (W * np.stack([U[:, s] @ Y[s] for s in range(S)], 1)).sum(1) / Y.size
    else:
        U = _counts(rng.integers(0, P, (N_BOOT, P)), P)
        W = _counts(rng.integers(0, S, (N_BOOT, S)), S)
        draws = ((W @ Y) * U).sum(1) / Y.size
    return float(Y.mean()), _interval(draws)
