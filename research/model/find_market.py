import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

url = "https://gateway.polymarket.us/v1/search?" + urlencode({
    "query": "Gold",
    "limit": 20,
})

request = Request(
    url,
    headers={"User-Agent": "StudentMarketResearch/1.0"},
)

with urlopen(request, timeout=30) as response:
    data = json.load(response)

now = datetime.now(timezone.utc)
found = {}

for event in data.get("events", []):
    for market in event.get("markets", []):
        terms = market.get("assetPriceTerms") or {}
        asset = terms.get("asset") or {}

        # Identify the actual asset, not just the word "Gold".
        if (
            asset.get("symbol") != "gold"
            or asset.get("assetClass") != "ASSET_CLASS_COMMODITY"
            or terms.get("horizon") != "1h"
            or terms.get("marketType") != "ASSET_PRICE_MARKET_TYPE_UP_DOWN"
        ):
            continue

        if not market.get("active") or market.get("closed"):
            continue

        if not terms.get("windowStart") or not terms.get("windowEnd"):
            continue

        start = datetime.fromisoformat(
            terms["windowStart"].replace("Z", "+00:00")
        )
        end = datetime.fromisoformat(
            terms["windowEnd"].replace("Z", "+00:00")
        )

        # Only include a window already underway and not expired.
        if not start <= now < end:
            continue

        threshold = terms.get("priceToBeat") or {}

        if threshold.get("currency") != "USD":
            continue

        if threshold.get("value") is None:
            continue

        found[market["slug"]] = market

        print("\nContract:", market.get("question"))
        print("Identifier:", market["slug"])
        print("Price to beat: $", threshold["value"], sep="")
        print("Deadline UTC:", end.isoformat())
        print("Hours remaining:", round((end - now).total_seconds() / 3600, 3))
        print("Rules:", market.get("description") or "Not provided")

folder = Path(__file__).resolve().parent / "data"
folder.mkdir(exist_ok=True)

(folder / "gold_markets.json").write_text(
    json.dumps({
        "retrieved_utc": now.isoformat(),
        "markets": list(found.values()),
    }, indent=2),
    encoding="utf-8",
)

if not found:
    print("No current hourly gold contract found in these search results.")
    print("This search is not an exhaustive list of markets.")
else:
    print("\nSaved contract details to data/gold_markets.json")