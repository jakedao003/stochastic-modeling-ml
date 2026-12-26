import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import stdev

ROOT = Path(__file__).resolve().parent


def calculate_return(by_time, last_timestamp, minutes):
    # A 5-minute close-to-close return requires 6 candle closes.
    timestamps = range(
        last_timestamp - minutes * 60,
        last_timestamp + 1,
        60,
    )

    window = [by_time.get(timestamp) for timestamp in timestamps]

    if any(candle is None for candle in window):
        raise ValueError("A required minute is missing.")

    if any(candle["tickCount"] <= 0 for candle in window):
        raise ValueError("The interval contains carried-forward prices.")

    closes = [float(candle["close"]) for candle in window]

    if any(not math.isfinite(price) or price <= 0 for price in closes):
        raise ValueError("Invalid closing price.")

    return closes[-1] / closes[0] - 1

def minute_volatility(by_time, last_timestamp, minutes, min_valid):
    returns = []

    for timestamp in range(
        last_timestamp - (minutes - 1) * 60,
        last_timestamp + 1,
        60,
    ):
        previous = by_time.get(timestamp - 60)
        current = by_time.get(timestamp)

        # Never calculate across a missing or carried-forward minute.
        if previous is None or current is None:
            continue

        if previous["tickCount"] <= 0 or current["tickCount"] <= 0:
            continue

        old_price = float(previous["close"])
        new_price = float(current["close"])

        if (
            not math.isfinite(old_price)
            or not math.isfinite(new_price)
            or old_price <= 0
            or new_price <= 0
        ):
            raise ValueError("Invalid price in volatility calculation.")

        returns.append(math.log(new_price / old_price))

    if len(returns) < max(2, min_valid):
        raise ValueError(
            f"Need at least {min_valid} valid minute returns; "
            f"found {len(returns)}."
        )

    return stdev(returns), len(returns)

def main():
    path = ROOT / "data" / "gold_minutes.json"
    saved = json.loads(path.read_text(encoding="utf-8"))

    if saved["request"]["assets"] != "commodity:gold":
        raise ValueError("Expected a gold download.")

    matching = [
        series
        for series in saved["response"]["series"]
        if series["asset"]["symbol"] == "gold"
        and series["asset"]["assetClass"] == "ASSET_CLASS_COMMODITY"
    ]

    if len(matching) != 1:
        raise ValueError("Expected exactly one gold series.")

    series = matching[0]

    if (
        series["currency"] != "USD"
        or series["bucket"] != "ASSET_PRICE_BUCKET_1M"
    ):
        raise ValueError("Expected one-minute prices in USD.")

    start = saved["request"]["from"]
    end = saved["request"]["to"] + 1

    if start % 60 != 0 or end % 60 != 0:
        raise ValueError("Download boundaries must align to minutes.")

    # Require a recent download for this current-market display.
    age = datetime.now(timezone.utc).timestamp() - end

    if not 0 <= age <= 120:
        raise ValueError("Data is stale. Run download_minutes.py again.")

    candles = [
        candle
        for candle in series["candles"]
        if start <= candle["timestamp"] < end
    ]

    by_time = {candle["timestamp"]: candle for candle in candles}

    if len(by_time) != len(candles):
        raise ValueError("Duplicate timestamps found.")

    # Anchor every interval to the same last completed minute.
    last_timestamp = end - 60
    as_of = datetime.fromtimestamp(end, tz=timezone.utc)

    print("RECENT GOLD RETURNS — observations only")
    print("Completed candles through:", as_of.isoformat())

    for minutes in (1, 5, 15):
        try:
            change = calculate_return(by_time, last_timestamp, minutes)

            if change > 0:
                direction = "RISING"
            elif change < 0:
                direction = "FALLING"
            else:
                direction = "UNCHANGED"

            print(f"{minutes:>2}-minute return: {change:+.4%} | {direction}")

        except ValueError as error:
            print(f"{minutes:>2}-minute return: UNAVAILABLE | {error}")
    print("\nCONSECUTIVE FIVE-MINUTE INTERVALS")

    try:
        previous = calculate_return(
            by_time,
            last_timestamp - 5 * 60,
            5,
        )
        recent = calculate_return(
            by_time,
            last_timestamp,
            5,
        )

        difference = recent - previous

        print(f"Previous 5 minutes: {previous:+.4%}")
        print(f"Most recent 5 minutes: {recent:+.4%}")
        print(
            "Change in five-minute return: "
            f"{difference * 100:+.4f} percentage points"
        )

    except ValueError as error:
        print("Comparison unavailable:", error)

    print("\nVOLATILITY COMPARISON")

    try:
        # Require all 30 recent returns to be available.
        recent_vol, recent_count = minute_volatility(
            by_time,
            last_timestamp,
            minutes=30,
            min_valid=30,
        )

        # Earlier 24-hour window, excluding the recent 30 minutes.
        # Require at least 720 valid returns as a coverage check.
        baseline_vol, baseline_count = minute_volatility(
            by_time,
            last_timestamp - 30 * 60,
            minutes=24 * 60,
            min_valid=720,
        )

        print(
            f"Recent one-minute volatility: {recent_vol:.4%} "
            f"({recent_count}/30 returns)"
        )
        print(
            f"Baseline one-minute volatility: {baseline_vol:.4%} "
            f"({baseline_count}/1440 returns)"
        )

        if baseline_vol > 0:
            ratio = recent_vol / baseline_vol
            print(f"Recent / baseline volatility: {ratio:.2f}x")
        else:
            print("Ratio unavailable: baseline volatility is zero.")

        print("Both values measure one-minute return variability.")
        print("Baseline excludes gaps and is not adjusted for trading session.")

    except ValueError as error:
        print("Volatility unavailable:", error)

    # Recalculate the required measurements.
    # If any required window is unavailable, do not save a new snapshot.
    return_1m = calculate_return(by_time, last_timestamp, 1)
    return_5m = calculate_return(by_time, last_timestamp, 5)
    return_15m = calculate_return(by_time, last_timestamp, 15)
    previous_5m = calculate_return(by_time, last_timestamp - 300, 5)

    recent_vol, recent_count = minute_volatility(
        by_time, last_timestamp, minutes=30, min_valid=30
    )
    baseline_vol, baseline_count = minute_volatility(
        by_time,
        last_timestamp - 1800,
        minutes=1440,
        min_valid=720,
    )

    captured = datetime.now(timezone.utc)

    if not 0 <= (captured - as_of).total_seconds() <= 120:
        raise ValueError("Data became stale before saving features.")

    snapshot = {
        "schema_version": 1,
        "asset": "commodity:gold",
        "captured_utc": captured.isoformat(),
        "data_through_utc": as_of.isoformat(),
        "source_downloaded_utc": saved["downloaded_utc"],
        "source_request": saved["request"],
        "return_1m": return_1m,
        "return_5m": return_5m,
        "return_15m": return_15m,
        "previous_return_5m": previous_5m,
        "change_in_5m_return": return_5m - previous_5m,
        "recent_volatility_1m": recent_vol,
        "baseline_volatility_1m": baseline_vol,
        "volatility_ratio": (
            recent_vol / baseline_vol if baseline_vol > 0 else None
        ),
        "recent_window_minutes": 30,
        "baseline_window_minutes": 1440,
        "baseline_excludes_latest_minutes": 30,
        "recent_valid_returns": recent_count,
        "baseline_valid_returns": baseline_count,
        "return_units": "decimal simple returns",
        "volatility_units": "standard deviation of one-minute log returns",
        "session_adjusted": False,
    }

    archive_folder = ROOT / "data" / "features"
    archive_folder.mkdir(parents=True, exist_ok=True)

    filename = captured.strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    archive_path = archive_folder / filename
    latest_path = ROOT / "data" / "gold_features.json"

    snapshot_text = json.dumps(snapshot, indent=2, allow_nan=False)
    archive_path.write_text(snapshot_text, encoding="utf-8")
    latest_path.write_text(snapshot_text, encoding="utf-8")

    print("\nSaved feature snapshot:", archive_path)
    print("Latest feature file:", latest_path)
    print("\nThese describe past movement, not settlement probabilities.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Stopped: {type(error).__name__}: {error}")
