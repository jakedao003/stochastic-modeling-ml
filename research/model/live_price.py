import json
import math
import time
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def get_gold_price():
    now = int(time.time())

    parameters = {
        "assets": "commodity:gold",
        "from": now - 120,
        "to": now - 1,
        "bucket": "ASSET_PRICE_BUCKET_1S",
    }

    url = (
        "https://gateway.polymarket.us/v1/asset-prices/history?"
        + urlencode(parameters)
    )

    request = Request(
        url,
        headers={"User-Agent": "StudentMarketResearch/1.0"},
    )

    with urlopen(request, timeout=15) as response:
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

    if (
        series["currency"] != "USD"
        or series["bucket"] != "ASSET_PRICE_BUCKET_1S"
    ):
        raise ValueError("Unexpected currency or candle interval.")

    published = [
        candle
        for candle in series["candles"]
        if candle["tickCount"] > 0
        and now - 120 <= candle["timestamp"] <= now - 1
    ]

    if not published:
        raise ValueError("No recent published gold prices found.")

    latest = max(published, key=lambda candle: candle["timestamp"])
    price = float(latest["close"])
    age = time.time() - latest["timestamp"]

    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid gold price.")

    if not 0 <= age <= 15:
        raise ValueError(
            f"Price is {age:.1f} seconds old. Try again during market hours."
        )

    return {
        "price": price,
        "timestamp": latest["timestamp"],
        "age_seconds": age,
    }


if __name__ == "__main__":
    result = get_gold_price()

    observed = datetime.fromtimestamp(
        result["timestamp"], timezone.utc
    )

    print(f"Gold reference price: ${result['price']:,.2f}")
    print(f"Observed UTC: {observed.isoformat()}")
    print(f"Age when fetched: {result['age_seconds']:.1f} seconds")