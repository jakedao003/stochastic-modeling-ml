import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ARCHIVE = DATA / 'minute_history'
OUTPUT = DATA / 'backtest' / 'gold_1m.json'
BUCKET = 'ASSET_PRICE_BUCKET_1M'


def read_archive(path):
    saved = json.loads(path.read_text(encoding='utf-8'))
    req = saved['request']
    seen = datetime.fromisoformat(saved['downloaded_utc'])
    if seen.tzinfo is None:
        raise ValueError(f'Missing timezone in {path.name}')
    gold = [
        series for series in saved['response']['series']
        if series['asset']['symbol'] == 'gold'
        and series['asset']['assetClass'] == 'ASSET_CLASS_COMMODITY'
    ]
    if req['assets'] != 'commodity:gold' or len(gold) != 1:
        raise ValueError(f'Unexpected asset in {path.name}')
    series = gold[0]
    if series['currency'] != 'USD' or series['bucket'] != BUCKET:
        raise ValueError(f'Expected USD minute candles in {path.name}')
    for candle in series['candles']:
        t = candle['timestamp']
        if type(t) is not int or t % 60:
            raise ValueError(f'Bad timestamp in {path.name}')
        if t < req['from'] or t + 59 > req['to'] or t + 60 > seen.timestamp():
            continue
        ticks = candle['tickCount']
        price = float(candle['close'])
        if type(ticks) is not int or ticks < 0:
            raise ValueError(f'Bad tick count at {t}')
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f'Bad close at {t}')
        yield (t + 60, price, ticks, seen)


def main():
    files = sorted(ARCHIVE.glob('*.json'))
    unique = {}
    for path in files:
        for end, price, ticks, seen in read_archive(path):
            old = unique.get(end)
            if old and old[:2] != (price, ticks):
                raise ValueError(f'Conflicting close or tick count at {end}')
            if old is None or seen < old[2]:
                unique[end] = (price, ticks, seen)
    if not unique:
        raise ValueError('No completed gold candles found.')

    rows = []
    for end in sorted(unique):
        price, ticks, seen = unique[end]
        previous = unique.get(end - 60)
        change = None
        if ticks > 0 and previous and (previous[1] > 0):
            change = math.log(price / previous[0])
        rows.append({
            'end_ts': end,
            'end_utc': datetime.fromtimestamp(end, timezone.utc).isoformat(),
            'first_seen_utc': seen.astimezone(timezone.utc).isoformat(),
            'close_usd': price,
            'tick_count': ticks,
            'log_return_1m': change,
        })

    span = (max(unique) - min(unique)) // 60 + 1
    carried = sum((row['tick_count'] == 0 for row in rows))
    valid = sum((row['log_return_1m'] is not None for row in rows))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rows, indent=2, allow_nan=False)
    temp = OUTPUT.with_suffix('.tmp')
    temp.write_text(text, encoding='utf-8')
    temp.replace(OUTPUT)
    print(f"{len(rows)} minutes, {valid} returns, {carried} carried forward, {span - len(rows)} missing")


if __name__ == "__main__":
    main()
