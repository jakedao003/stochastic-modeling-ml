import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
HISTORY_HOURS = 48
BUCKET = "ASSET_PRICE_BUCKET_1M"


def main():
    if not 1 <= HISTORY_HOURS <= 60:
        raise ValueError("Use between 1 and 60 hours.")

    # Exclude the minute that is still in progress.
    end = int(time.time()) // 60 * 60
    start = end - HISTORY_HOURS * 3600

    parameters = {
        "assets": "commodity:gold",
        "from": start,
        "to": end - 1,
        "bucket": BUCKET,
    }

    url = (
        "https://gateway.polymarket.us/v1/asset-prices/history?"
        + urlencode(parameters)
    )
    request = Request(
        url,
        headers={"User-Agent": "StudentMarketResearch/1.0"},
    )

    print("Downloading one-minute gold price history...")

    with urlopen(request, timeout=30) as response:
        data = json.load(response)

    matching = [
        series
        for series in data["series"]
        if series["asset"]["symbol"] == "gold"
        and series["asset"]["assetClass"] == "ASSET_CLASS_COMMODITY"
    ]

    if len(matching) != 1:
        raise ValueError("Expected exactly one gold price series.")

    series = matching[0]

    if series["currency"] != "USD" or series["bucket"] != BUCKET:
        raise ValueError("Unexpected currency or candle interval.")

    candles = sorted(
        [
            candle
            for candle in series["candles"]
            if start <= candle["timestamp"] < end
        ],
        key=lambda candle: candle["timestamp"],
    )

    if not candles:
        raise ValueError("No completed minute candles were returned.")

    timestamps = [candle["timestamp"] for candle in candles]

    if len(timestamps) != len(set(timestamps)):
        raise ValueError("Duplicate candle timestamps found.")

    for candle in candles:
        if candle["timestamp"] % 60 != 0:
            raise ValueError("A candle is not aligned to a minute.")

        ticks = candle["tickCount"]
        if (
            isinstance(ticks, bool)
            or not isinstance(ticks, int)
            or ticks < 0
        ):
            raise ValueError("Invalid publication count.")

        for field in ("open", "high", "low", "close"):
            price = float(candle[field])
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"Invalid {field} price.")

    published = [
        candle for candle in candles if candle["tickCount"] > 0
    ]
    carried_forward = len(candles) - len(published)
    requested = HISTORY_HOURS * 60

    downloaded = datetime.now(timezone.utc)
    saved_data = {
        "downloaded_utc": downloaded.isoformat(),
        "request": parameters,
        "response": data,
    }

    # Preserve each download for later research.
    archive = ROOT / "data" / "minute_history"
    archive.mkdir(parents=True, exist_ok=True)

    filename = downloaded.strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    archive_path = archive / filename
    latest_path = ROOT / "data" / "gold_minutes.json"

    text = json.dumps(saved_data, indent=2, allow_nan=False)
    archive_path.write_text(text, encoding="utf-8")
    latest_path.write_text(text, encoding="utf-8")

    print(f"Requested minutes: {requested}")
    print(f"Returned completed minutes: {len(candles)}")
    print(f"Minutes with published prices: {len(published)}")
    print(f"Carried-forward minutes: {carried_forward}")
    print(f"Requested minutes absent from response: {requested - len(candles)}")

    if published:
        latest_end = datetime.fromtimestamp(
            published[-1]["timestamp"] + 60,
            tz=timezone.utc,
        )
        print("Latest published-price candle ended:", latest_end.isoformat())
    else:
        print("No new price publications in the returned window.")

    print("Latest file:", latest_path)
    print("Archive:", archive_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Stopped: {type(error).__name__}: {error}")