import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from live_price import get_gold_price
from pricing import digital_above
from volatility import calculate_volatility

ROOT = Path(__file__).resolve().parent


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main():
    # Read the contract found by find_market.py.
    saved = json.loads(
        (ROOT / "data" / "gold_markets.json").read_text(
            encoding="utf-8"
        )
    )

    if len(saved["markets"]) != 1:
        raise ValueError(
            "Expected one current contract. Run find_market.py again."
        )

    slug = saved["markets"][0]["slug"]

    # Refresh its details rather than trusting the saved status.
    url = (
        "https://gateway.polymarket.us/v1/market/slug/"
        + quote(slug, safe="")
    )
    request = Request(
        url,
        headers={"User-Agent": "StudentMarketResearch/1.0"},
    )

    with urlopen(request, timeout=15) as response:
        market = json.load(response)["market"]

    if (
        market["slug"] != slug
        or not market.get("active")
        or market.get("closed")
    ):
        raise ValueError("Contract unavailable. Run find_market.py again.")

    terms = market["assetPriceTerms"]
    asset = terms["asset"]

    if (
        asset["symbol"] != "gold"
        or asset["assetClass"] != "ASSET_CLASS_COMMODITY"
        or terms["marketType"] != "ASSET_PRICE_MARKET_TYPE_UP_DOWN"
        or terms["horizon"] != "1h"
    ):
        raise ValueError("This script supports hourly gold Up/Down only.")

    start = parse_time(terms["windowStart"])
    deadline = parse_time(terms["windowEnd"])

    if (deadline - start).total_seconds() != 3600:
        raise ValueError("Expected a one-hour contract window.")

    threshold = terms["priceToBeat"]

    if threshold["currency"] != "USD" or terms.get("priceDecimals") != 2:
        raise ValueError("Expected a USD threshold rounded to cents.")

    strike = Decimal(threshold["value"])

    if not strike.is_finite() or strike <= 0:
        raise ValueError("Invalid contract threshold.")

    if strike != strike.quantize(Decimal("0.01")):
        raise ValueError("Threshold must be expressed in whole cents.")

    features = json.loads(
        (ROOT / "data" / "gold_features.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        features.get("schema_version") != 1
        or features.get("asset") != "commodity:gold"
    ):
        raise ValueError("Unexpected feature format or asset.")

    volatility = calculate_volatility()

    live = get_gold_price()

    observed = datetime.fromtimestamp(
        live["timestamp"], timezone.utc
    )
    now = datetime.now(timezone.utc)

    feature_through = parse_time(features["data_through_utc"])
    feature_downloaded = parse_time(features["source_downloaded_utc"])
    feature_captured = parse_time(features["captured_utc"])

    feature_times = (
        feature_through,
        feature_downloaded,
        feature_captured,
    )

    if any(timestamp.tzinfo is None for timestamp in feature_times):
        raise ValueError("Feature timestamps must include a timezone.")

    if not feature_through <= feature_downloaded <= feature_captured <= now:
        raise ValueError(
            "Feature timestamps are out of order or future-dated."
        )

    if (
        not 0 <= (observed - feature_through).total_seconds() <= 120
        or not 0 <= (now - feature_captured).total_seconds() <= 120
    ):
        raise ValueError(
            "Features are stale or ahead of the reference price. "
            "Run download_minutes.py and minute_features.py again."
        )

    if not start <= observed <= now < deadline:
        raise ValueError("Contract window changed. Run find_market.py again.")

    if (now - observed).total_seconds() > 15:
        raise ValueError("Reference price became stale. Run this script again.")

    if (deadline - now).total_seconds() < 60:
        raise ValueError("Less than one minute remains. Wait for a new window.")

    volatility_time = parse_time(volatility["as_of_utc"])
    volatility_age = (observed - volatility_time).total_seconds()

    if not 0 <= volatility_age <= 7200:
        raise ValueError(
            "Volatility data is stale or future-dated. "
            "Run download_prices.py again."
        )

    # Approximate nearest-cent settlement using a half-cent boundary.
    model_strike = float(strike - Decimal("0.005"))

    # Forecast from the price observation's time to the deadline.
    hours = (deadline - observed).total_seconds() / 3600

    probability, value = digital_above(
        spot=live["price"],
        strike=model_strike,
        hours=hours,
        sigma_hourly=volatility["hourly_volatility"],
    )

    result = {
        "contract_id": slug,
        "forecast_generated_utc": now.isoformat(),
        "price_observed_utc": observed.isoformat(),
        "deadline_utc": deadline.isoformat(),
        "spot": live["price"],
        "contract_threshold": str(strike),
        "model_threshold": model_strike,
        "hours_remaining_at_observation": hours,
        "hourly_volatility": volatility["hourly_volatility"],
        "volatility_as_of_utc": volatility["as_of_utc"],
        "returns_used": volatility["used_returns"],
        "risk_neutral_probability_up": probability,
        "model_value": value,
        "minute_features": features,
        "minute_features_used_in_probability": False,
        "assumptions": [
            "Zero interest and net carry",
            "Constant volatility and continuous lognormal price changes",
            "Half-cent settlement approximation",
            "No fees or execution model",
        ],
        "contract_rules": market.get("description"),
    }

    folder = ROOT / "data" / "forecasts"
    folder.mkdir(parents=True, exist_ok=True)
    filename = now.strftime("%Y%m%dT%H%M%S%fZ") + ".json"

    (folder / filename).write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nRESEARCH ESTIMATE — no orders placed")
    print("Contract:", slug)
    print(f"Gold reference price: ${live['price']:,.2f}")
    print(f"Contract threshold: ${strike:,.2f}")
    print(f"Minutes remaining at observation: {hours * 60:.2f}")
    print(f"Risk-neutral probability of Up: {probability:.2%}")
    print(f"Model value per $1 payout: ${value:.4f}")
    print("Minute features attached through:", feature_through.isoformat())
    print("Features recorded for evaluation; probability model unchanged.")
    print("Saved:", folder / filename)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Stopped: {type(error).__name__}: {error}")
