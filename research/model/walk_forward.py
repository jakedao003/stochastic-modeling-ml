"""Estimate volatility from completed minutes through a single forecast cutoff."""
from math import sqrt
from statistics import stdev

import numpy as np

MINUTE = 60
HALF_LIFE = 10
MIN_BASELINE = 720
BLOCK_MINUTES = 15


class Unavailable(ValueError):
    """Expected data coverage or estimation failure for one window."""


def hourly_volatility(history, cutoff):
    """Update the baseline variance with 30 minutes of returns."""
    boundary = cutoff - 30 * MINUTE
    baseline = [
        history[t] for t in range(boundary - 1439 * MINUTE, boundary + 1, MINUTE)
        if t in history
    ]
    if len(baseline) < MIN_BASELINE:
        raise Unavailable("insufficient_baseline")

    variance = stdev(baseline) ** 2
    decay = 0.5 ** (1 / HALF_LIFE)
    for t in range(boundary + MINUTE, cutoff + 1, MINUTE):
        if t not in history:
            raise Unavailable("missing_recent_return")
        variance = decay * variance + (1 - decay) * history[t] ** 2
    if variance <= 0:
        raise Unavailable("zero_variance")
    return sqrt(60 * variance), len(baseline)


def fit_heston(history):
    """Estimate Heston parameters from complete 15-minute blocks."""
    dt = BLOCK_MINUTES / 60
    groups = {}
    for t, change in history.items():
        # The return ending at 12:15 belongs to the 12:00-12:15 block.
        block = (t - 1) // (BLOCK_MINUTES * MINUTE)
        groups.setdefault(block, []).append(change)

    q = {
        i: float(np.sum(np.square(changes)) / dt)
        for i, changes in groups.items() if len(changes) == BLOCK_MINUTES
    }
    adjusted = {i: sum(groups[i]) + 0.5 * dt * q[i] for i in q}

    def cov(x, lag):
        pairs = [(x[i], q[i + lag]) for i in q if i + 1 in q and i + lag in q]
        if len(pairs) < 3:
            raise Unavailable("too_few_adjacent_blocks")
        return float(np.cov(np.array(pairs).T, ddof=0)[0, 1])

    c1, c2 = cov(q, 1), cov(q, 2)
    if not 0 < c2 < c1:
        raise Unavailable("unstable_mean_reversion")
    theta = float(np.mean(list(q.values())))
    kappa = -np.log(c2 / c1) / dt
    g = (-np.expm1(-kappa * dt) / (kappa * dt)) ** 2
    xi = sqrt(2 * kappa * c1 / (theta * g))
    rho = cov(adjusted, 1) / (theta * xi * dt * g)
    if not np.isfinite([theta, kappa, xi, rho]).all() or abs(rho) > 1:
        raise Unavailable("unstable_parameters")
    return dict(kappa=float(kappa), theta=theta, xi=xi, rho=float(rho)), len(q)
