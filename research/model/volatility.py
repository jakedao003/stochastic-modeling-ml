import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from config import LOOKBACK_HOURS


def calculate_volatility():
    path = Path(__file__).resolve().parent / "data" / "gold_history.json"
    return volatility_from_history(json.loads(path.read_text(encoding="utf-8")))


def volatility_from_history(saved):
    """Use the same estimator for saved and in-memory hourly downloads."""
    if LOOKBACK_HOURS < 2:
        raise ValueError("Use at least two hourly returns.")

    matching = [
        series
        for series in saved["response"]["series"]
        if series["asset"]["symbol"] == "gold"
        and series["asset"]["assetClass"] == "ASSET_CLASS_COMMODITY"
    ]

    if len(matching) != 1:
        raise ValueError("Expected exactly one gold price series.")

    series = matching[0]

    if (
        series["currency"] != "USD"
        or series["bucket"] != "ASSET_PRICE_BUCKET_1H"
    ):
        raise ValueError("Expected hourly gold prices in USD.")

    candles = sorted(
        [
            candle
            for candle in series["candles"]
            if saved["request"]["from"]
            <= candle["timestamp"]
            <= saved["request"]["to"]
        ],
        key=lambda candle: candle["timestamp"],
    )

    timestamps = [candle["timestamp"] for candle in candles]

    if len(timestamps) != len(set(timestamps)):
        raise ValueError("Duplicate candle timestamps found.")

    returns = []

    for previous, current in zip(candles, candles[1:]):
        # Both hours must contain actual price publications.
        if previous["tickCount"] <= 0 or current["tickCount"] <= 0:
            continue

        # Never treat a multi-hour gap as a one-hour return.
        if current["timestamp"] - previous["timestamp"] != 3600:
            continue

        old_price = float(previous["close"])
        new_price = float(current["close"])

        if not all(
            math.isfinite(price) and price > 0
            for price in (old_price, new_price)
        ):
            raise ValueError("Invalid closing price.")

        log_return = math.log(new_price / old_price)
        returns.append((current["timestamp"] + 3600, log_return))

    if len(returns) < LOOKBACK_HOURS:
        raise ValueError(
            f"Need {LOOKBACK_HOURS} valid returns; found {len(returns)}."
        )

    selected = returns[-LOOKBACK_HOURS:]
    volatility = statistics.stdev(value for _, value in selected)

    return {
        "hourly_volatility": volatility,
        "available_returns": len(returns),
        "used_returns": len(selected),
        "as_of_utc": datetime.fromtimestamp(
            selected[-1][0], timezone.utc
        ).isoformat(),
    }


if __name__ == "__main__":
    result = calculate_volatility()

    print(f"Valid hourly returns: {result['available_returns']}")
    print(f"Returns used: {result['used_returns']}")
    print(f"Hourly volatility: {result['hourly_volatility']:.4%}")
    print(f"Latest included hour ended: {result['as_of_utc']}")
