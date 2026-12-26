import numpy as np


def simulate(spot, hours, sigma, paths=1_000_000, steps=15, seed=42, samples=None,
             *, kappa=2.0, theta=None, xi=0.003, rho=-0.3):
    if theta is None:
        theta = sigma ** 2
    if not np.isfinite([spot, hours, sigma, kappa, theta, xi, rho]).all():
        raise ValueError('Inputs must be finite.')
    if min(spot, hours, sigma, paths, steps) <= 0:
        raise ValueError('Prices, time, volatility and counts must be positive.')
    if min(kappa, theta, xi) < 0 or abs(rho) > 1:
        raise ValueError('Invalid Heston parameters.')

    dt = hours / steps
    price_rng = np.random.default_rng(seed)
    extra_rng = np.random.default_rng([seed, 1])
    prices = np.full(paths, spot, dtype=float)
    v = np.full(paths, sigma ** 2, dtype=float)
    if samples is not None:
        samples.append(prices[:150].copy())

    for _ in range(steps):
        z_price = price_rng.standard_normal(paths)
        z_extra = extra_rng.standard_normal(paths)
        z_var = rho * z_price + np.sqrt(1 - rho ** 2) * z_extra
        # Full truncation uses nonnegative variance in both updates.
        positive_v = np.maximum(v, 0.0)
        scale = np.sqrt(positive_v * dt)
        prices *= np.exp(-0.5 * positive_v * dt + scale * z_price)
        v += kappa * (theta - positive_v) * dt + xi * scale * z_var
        if samples is not None:
            samples.append(prices[:150].copy())
    return prices
