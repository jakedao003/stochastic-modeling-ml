import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from config import ASSETS, HISTORY_DAYS

# Start with gold. Later, change this to Bitcoin or Silver.
ASSET_NAME = "Gold"

if not 1 <= HISTORY_DAYS <= 149:
    raise ValueError("Use between 1 and 149 days for hourly downloads.")

# Stop at the beginning of the current hour.
# This excludes the hour that is still in progress.
end = int(time.time()) // 3600 * 3600
start = end - HISTORY_DAYS * 24 * 3600

parameters = {
    "assets": ASSETS[ASSET_NAME],
    "from": start,
    "to": end - 1,
    "bucket": "ASSET_PRICE_BUCKET_1H",
}

url = (
    "https://gateway.polymarket.us/v1/asset-prices/history?"
    + urlencode(parameters)
)

request = Request(
    url,
    headers={"User-Agent": "StudentMarketResearch/1.0"},
)

print(f"Downloading {ASSET_NAME} price history...")

with urlopen(request, timeout=30) as response:
    data = json.load(response)

asset_class, symbol = ASSETS[ASSET_NAME].split(":")

matching = [
    series
    for series in data["series"]
    if series["asset"]["symbol"] == symbol
    and series["asset"]["assetClass"]
    == "ASSET_CLASS_" + asset_class.upper()
]

if len(matching) != 1:
    raise ValueError("The response did not contain the expected asset.")

series = matching[0]

if series["currency"] != "USD":
    raise ValueError("Unexpected price currency.")

if series["bucket"] != "ASSET_PRICE_BUCKET_1H":
    raise ValueError("Unexpected candle interval.")

candles = [
    candle
    for candle in series["candles"]
    if start <= candle["timestamp"] < end
]

if not candles:
    raise ValueError("No completed hourly candles were returned.")

folder = Path(__file__).resolve().parent / "data"
folder.mkdir(exist_ok=True)

output = folder / f"{ASSET_NAME.lower()}_history.json"

saved_data = {
    "downloaded_utc": datetime.now(timezone.utc).isoformat(),
    "request": parameters,
    "response": data,
}

output.write_text(
    json.dumps(saved_data, indent=2),
    encoding="utf-8",
)

published = sum(candle["tickCount"] > 0 for candle in candles)
carried_forward = sum(candle["tickCount"] == 0 for candle in candles)

print(f"Requested hours: {HISTORY_DAYS * 24}")
print(f"Returned completed hours: {len(candles)}")
print(f"Hours with published prices: {published}")
print(f"Carried-forward hours: {carried_forward}")
print(f"Saved to: {output}")