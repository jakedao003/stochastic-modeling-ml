import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / 'data' / 'backtest'
SOURCE = FOLDER / 'gold_1m.json'
OUTPUT = FOLDER / 'gold_windows.json'
MINUTE = 60
HOUR = 60 * MINUTE


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def build_windows(rows):
    prices = {}
    for row in rows:
        t = row['end_ts']
        if t % MINUTE or t in prices:
            raise ValueError(f'Invalid or duplicate minute: {t}')
        if row['tick_count'] > 0:
            prices[t] = row['close_usd']
        else:
            prices[t] = None
    if not prices:
        raise ValueError('The dataset is empty.')

    first = (min(prices) + HOUR - 1) // HOUR * HOUR
    last = max(prices) // HOUR * HOUR
    inputs = []
    labels = {}
    skipped = 0
    for start in range(first, last, HOUR):
        cutoff = start + 45 * MINUTE
        end = start + HOUR
        key = utc(start)
        if any((prices.get(t) is None for t in range(start, cutoff + 1, MINUTE))):
            skipped += 1
            continue
        inputs.append({
            'id': key,
            'start_ts': start,
            'cutoff_ts': cutoff,
            'cutoff_utc': utc(cutoff),
            'end_ts': end,
            'end_utc': utc(end),
            'threshold_usd': prices[start],
            'spot_usd': prices[cutoff],
        })
        # A missing outcome must never remove an earlier forecast.
        if any((prices.get(t) is None for t in range(cutoff + MINUTE, end + 1, MINUTE))):
            continue
        labels[key] = {'final_usd': prices[end], 'outcome_up': int(prices[end] >= prices[start])}
    return (inputs, labels, skipped)


def main():
    rows = json.loads(SOURCE.read_text(encoding='utf-8'))
    inputs, labels, skipped = build_windows(rows)
    data = {'mode': 'historical_minute_close_proxy', 'inputs': inputs, 'labels': labels}
    temp = OUTPUT.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(OUTPUT)
    print(f"{len(inputs)} windows, {len(labels)} outcomes, {skipped} skipped")
    return rows, inputs, labels, skipped


if __name__ == "__main__":
    main()
