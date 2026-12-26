import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from fees import standard_taker_fee

ROOT = Path(__file__).resolve().parent
PAPER_QUANTITY = 10

def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def check_forecast(forecast):
    now = datetime.now(timezone.utc)

    for field in ("forecast_generated_utc", "price_observed_utc"):
        age = (now - parse_time(forecast[field])).total_seconds()

        if not 0 <= age <= 15:
            raise ValueError(
                "Estimate is too old. Run estimate_market.py again."
            )

    remaining = (
        parse_time(forecast["deadline_utc"]) - now
    ).total_seconds()

    if remaining < 60:
        raise ValueError("Contract expired or has less than a minute left.")


def read_levels(rows):
    levels = []

    for row in rows:
        price = Decimal(str(row["px"]["value"]))
        quantity = Decimal(str(row["qty"]))

        if (
            row["px"]["currency"] != "USD"
            or not price.is_finite()
            or not quantity.is_finite()
            or not 0 < price < 1
            or quantity < 0
        ):
            raise ValueError("Invalid order-book level.")

        if quantity > 0:
            levels.append((price, quantity))

    if not levels:
        raise ValueError("One side of the order book is empty.")

    return levels


def main():
    files = sorted((ROOT / "data" / "forecasts").glob("*.json"))

    if not files:
        raise ValueError("Run estimate_market.py first.")

    forecast_file = files[-1]
    forecast = json.loads(forecast_file.read_text(encoding="utf-8"))
    check_forecast(forecast)

    slug = forecast["contract_id"]
    url = (
        "https://gateway.polymarket.us/v1/markets/"
        + quote(slug, safe="")
        + "/book"
    )

    request = Request(
        url,
        headers={"User-Agent": "StudentMarketResearch/1.0"},
    )

    with urlopen(request, timeout=10) as response:
        payload = json.load(response)

    received = datetime.now(timezone.utc)
    book = payload["marketData"]

    if (
        book["marketSlug"] != slug
        or book["state"] != "MARKET_STATE_OPEN"
    ):
        raise ValueError("Wrong contract or market is not open.")

    book_age = (
        received - parse_time(book["transactTime"])
    ).total_seconds()

    # Conservative research rule, not an exchange expiry rule.
    if not 0 <= book_age <= 60:
        raise ValueError("Book timestamp is outside our 60-second limit.")

    bids = read_levels(book["bids"])
    offers = read_levels(book["offers"])

    up_bid = max(price for price, _ in bids)
    up_ask = min(price for price, _ in offers)

    if up_bid >= up_ask:
        raise ValueError("Locked or crossed book; comparison skipped.")

    up_size = sum(qty for price, qty in offers if price == up_ask)
    down_size = sum(qty for price, qty in bids if price == up_bid)

    # Buying Down corresponds to selling Up at the Up bid.
    down_ask = Decimal("1") - up_bid

    # Current pricing model assumes zero interest.
    up_value = float(forecast["model_value"])
    down_value = 1.0 - up_value

    check_forecast(forecast)
    up_gap = up_value - float(up_ask)
    down_gap = down_value - float(down_ask)

    # Estimate fees for one fill of 10 shares at the displayed price.
    up_fee = standard_taker_fee(up_ask, PAPER_QUANTITY)
    down_fee = standard_taker_fee(down_ask, PAPER_QUANTITY)

    up_cost_per_share = up_ask + up_fee / PAPER_QUANTITY
    down_cost_per_share = down_ask + down_fee / PAPER_QUANTITY

    # These are valuation differences, not validated expected profits.
    up_after_fee = Decimal(str(up_value)) - up_cost_per_share
    down_after_fee = Decimal(str(down_value)) - down_cost_per_share

    up_depth_ok = up_size >= PAPER_QUANTITY
    down_depth_ok = down_size >= PAPER_QUANTITY

    up_candidate = up_after_fee > 0 and up_depth_ok
    down_candidate = down_after_fee > 0 and down_depth_ok

    if up_candidate or down_candidate:
        status = "REVIEW_ONLY"
        reason = (
            "A positive gap remains after estimated fees with enough "
            "displayed quantity. Slippage and model uncertainty remain."
        )
    elif max(up_after_fee, down_after_fee) <= 0:
        status = "SKIP"
        reason = "Neither outcome is below model value after estimated fees."
    else:
        status = "SKIP"
        reason = (
            "A positive gap exists, but displayed quantity is insufficient "
            "for our hypothetical purchase at that price."
        )

    print("\nRESEARCH COMPARISON — no orders placed")

    print("Research status:", status)
    print("Reason:", reason)

    print("Contract:", slug)
    print(f"Up bid / ask: ${up_bid:.4f} / ${up_ask:.4f}")
    print(f"Spread: ${up_ask - up_bid:.4f}")
    print(f"Displayed Up ask quantity: {up_size}")
    print(f"Equivalent Down ask: ${down_ask:.4f}")
    print(f"Displayed Down ask quantity: {down_size}")
    print(f"\nUp model value minus ask: ${up_value - float(up_ask):+.4f}")
    print(f"Down model value minus ask: ${down_value - float(down_ask):+.4f}")
    print(f"\nHypothetical shares per side: {PAPER_QUANTITY}")
    print(f"Estimated Up fee, total: ${up_fee:.2f}")
    print(f"Estimated Down fee, total: ${down_fee:.2f}")

    print(f"Up cost per share including fee: ${up_cost_per_share:.4f}")
    print(f"Down cost per share including fee: ${down_cost_per_share:.4f}")

    print(f"Up model value minus cost: ${up_after_fee:+.4f}")
    print(f"Down model value minus cost: ${down_after_fee:+.4f}")

    print(f"Enough displayed Up quantity: {up_depth_ok}")
    print(f"Enough displayed Down quantity: {down_depth_ok}")
    print("Assumes one fill at the displayed price, with no rebates.")
    print("Displayed quantity does not guarantee execution.")
    print("After-fee differences still exclude slippage and model uncertainty.")

    folder = ROOT / "data" / "comparisons"
    folder.mkdir(parents=True, exist_ok=True)

    record = {
        "received_utc": received.isoformat(),
        "forecast_file": forecast_file.name,
        "forecast": forecast,
        "order_book": payload,
        "up_model_minus_ask": up_value - float(up_ask),
        "down_model_minus_ask": down_value - float(down_ask),
        "research_status": status,
        "research_reason": reason,
        "paper_quantity": PAPER_QUANTITY,
        "fee_assumption": "Standard taker, single fill, no rebates",
        "estimated_up_fee": str(up_fee),
        "estimated_down_fee": str(down_fee),
        "up_cost_per_share": str(up_cost_per_share),
        "down_cost_per_share": str(down_cost_per_share),
        "up_model_minus_cost": str(up_after_fee),
        "down_model_minus_cost": str(down_after_fee),
        "up_depth_sufficient": up_depth_ok,
        "down_depth_sufficient": down_depth_ok,
    }

    filename = received.strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    (folder / filename).write_text(
        json.dumps(record, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("Saved comparison:", folder / filename)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Stopped: {type(error).__name__}: {error}")
