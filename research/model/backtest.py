"""Replay each UTC hour at :45, then score the forecasts at the next :00."""
import argparse
from collections import Counter

import numpy as np

import build_windows
import metrics
from heston import simulate
from pricing import digital_above
from walk_forward import (
    BLOCK_MINUTES, HALF_LIFE, MIN_BASELINE, Unavailable, fit_heston,
    hourly_volatility,
)


def forecast(window, history, paths, steps, seed):
    cutoff = window["cutoff_ts"]
    if history and max(history) > cutoff:
        raise ValueError("Future returns in forecast history")
    p = {"50/50": 0.5}
    record = {"window": window, "p_up": p, "status": "ok"}
    try:
        sigma, n = hourly_volatility(history, cutoff)
    except Unavailable as exc:
        record["status"] = str(exc)
        return record

    # A tie at the cent-rounded threshold is Up.
    strike = window["threshold_usd"] - 0.005
    spot = window["spot_usd"]
    hours = (window["end_ts"] - cutoff) / 3600
    window_seed = seed + window["start_ts"] // 3600
    record.update(sigma_hourly=sigma, baseline_returns=n, seed=window_seed)
    p["EWMA GBM"] = digital_above(spot, strike, hours, sigma)[0]

    def probability(**params):
        # Both variants receive identical shocks within this window.
        final = simulate(spot, hours, sigma, paths=paths, steps=steps,
                         seed=window_seed, **params)
        if not np.isfinite(final).all() or np.any(final <= 0):
            raise ArithmeticError(f"Invalid simulated price at {window['id']}")
        return float(np.mean(final >= strike))

    p["Default Heston"] = probability()
    try:
        params, blocks = fit_heston(history)
    except Unavailable as exc:
        record["status"] = str(exc)
        return record
    record.update(heston=params, calibration_blocks=blocks)
    p["Calibrated Heston"] = probability(**params)
    return record


def replay(rows, windows, labels, skipped, paths=5000, steps=240, seed=42):
    if paths <= 0 or steps <= 0 or seed < 0:
        raise ValueError("Paths and steps must be positive and seed nonnegative.")
    if any(a["end_ts"] >= b["end_ts"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Minute data must be in strictly increasing order.")

    history, records = {}, []
    index = 0
    for window in sorted(windows, key=lambda w: w["cutoff_ts"]):
        cutoff = window["cutoff_ts"]
        while index < len(rows) and rows[index]["end_ts"] <= cutoff:
            row = rows[index]
            change = row["log_return_1m"]
            if change is not None:
                if not np.isfinite(change):
                    raise ValueError(f"Invalid return at {row['end_ts']}")
                history[row["end_ts"]] = change
            index += 1
        records.append(forecast(window, history, paths, steps, seed))

    # Labels enter only after every forecast has been generated.
    for record in records:
        record["label"] = labels.get(record["window"]["id"])
    return {
        "mode": "historical_minute_close_proxy",
        "settings": {
            "paths_per_model": paths, "steps": steps, "base_seed": seed,
            "half_life_minutes": HALF_LIFE, "min_baseline_returns": MIN_BASELINE,
            "block_minutes": BLOCK_MINUTES, "forecast_minute_utc": 45,
            "history": "expanding by candle end time, ignoring archive arrival time",
        },
        "counts": {
            "full_hours": skipped + len(windows), "skipped_before_forecast": skipped,
            "inputs": len(records), "missing_labels": sum(r["label"] is None for r in records),
            "forecast_status": dict(Counter(r["status"] for r in records)),
        },
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.paths < 1 or args.steps < 1 or args.seed < 0:
        parser.error("Use positive paths and steps and a nonnegative seed.")
    if not build_windows.SOURCE.exists():
        parser.error("Run build_dataset.py first.")
    data = build_windows.main()
    print(f"\nReplaying {len(data[1])} windows with {args.paths:,} paths and "
          f"{args.steps} steps per Heston model...", flush=True)
    run = replay(*data, **vars(args))
    metrics.save(metrics.RESULTS, run)
    print("Saved:", metrics.RESULTS)
    metrics.report(run)


if __name__ == "__main__":
    main()
