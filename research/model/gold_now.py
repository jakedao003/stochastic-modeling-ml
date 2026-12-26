"""One read-only terminal snapshot of the current US hourly gold contract."""
import argparse
import json
import math
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np

from compare_market import read_levels
from fees import standard_taker_fee
from gold_ml import features, fit_predict, WARMUP, PENALTIES
from heston import simulate
from live_price import get_gold_price
from pricing import digital_above
from boost import predict, train
from volatility import volatility_from_history
from walk_forward import hourly_volatility, fit_heston, Unavailable

DATA = Path(__file__).resolve().parent / "data"
API = "https://gateway.polymarket.us/v1/"
UTC = timezone.utc
GBM_PATHS = 1_000_000
HESTON_PATHS = 25_000
BOOK_SHARES = 10


def timestamp(text):
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Timezone missing.")
    return t.timestamp()


def utc(ts):
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(route, params=None):
    url = API + route + ("?" + urlencode(params) if params else "")
    with urlopen(Request(url, headers={"User-Agent":"StudentMarketResearch/1.0"}),
                 timeout=10) as response:
        return json.load(response)


def gold_terms(m):
    t = m.get("assetPriceTerms") or {}
    a = t.get("asset") or {}
    return (a.get("symbol") == "gold" and a.get("assetClass") == "ASSET_CLASS_COMMODITY"
            and t.get("marketType") == "ASSET_PRICE_MARKET_TYPE_UP_DOWN"
            and t.get("horizon") == "1h")


def contract(m, slug, now):
    if (not gold_terms(m) or m["slug"] != slug or m.get("active") is not True
            or m.get("closed") is not False):
        raise ValueError("No verified open hourly gold market.")
    t = m["assetPriceTerms"]
    start, end = timestamp(t["windowStart"]), timestamp(t["windowEnd"])
    if not start <= now < end or end-start != 3600:
        raise ValueError("Contract is outside the current hour.")
    if end-now < 60:
        raise ValueError("Final minute of the contract. Wait for the next hour.")
    target = t.get("priceToBeat") or {}
    if target.get("currency") != "USD" or t.get("priceDecimals") != 2:
        raise ValueError("Missing or unsupported USD cutoff.")
    strike = Decimal(str(target["value"]))
    if not strike.is_finite() or strike <= 0 or strike != strike.quantize(Decimal(".01")):
        raise ValueError("Invalid threshold.")
    rules = (m.get("description") or "").lower()
    if "greater than or equal" not in rules or "nearest cent" not in rules:
        raise ValueError("Could not verify the Up tie rule and cent rounding.")
    return dict(slug=slug, start=start, end=end, strike=float(strike))


def discover(now):
    slug = datetime.fromtimestamp(now, UTC).strftime("cpausp-gold-updown-1h-%Y-%m-%d-%H00z")
    try:
        market = get("market/slug/" + slug)["market"]
    except HTTPError as exc:
        if exc.code != 404:
            raise
        events = get("search", {"query":"Gold", "limit":20})["events"]
        found = set()
        for event in events:
            for m in event.get("markets", []):
                if not gold_terms(m) or not m.get("active") or m.get("closed"):
                    continue
                t = m["assetPriceTerms"]
                if timestamp(t["windowStart"]) <= now < timestamp(t["windowEnd"]):
                    found.add(m["slug"])
        if len(found) != 1:
            raise ValueError(f"Found {len(found)} active hourly gold contracts. Need exactly one.")
        slug = found.pop()
        market = get("market/slug/" + quote(slug, safe=""))["market"]
    return contract(market, slug, now)


def history(interval, seconds, period):
    end = int(time.time())//seconds*seconds
    query = {"assets":"commodity:gold", "from":end-period, "to":end-1,
             "bucket":"ASSET_PRICE_BUCKET_"+interval}
    return {"request":query, "response":get("asset-prices/history", query)}


def minute_returns(saved, observed):
    req = saved["request"]
    matching = [s for s in saved["response"]["series"]
                if s["asset"]["symbol"] == "gold" and
                s["asset"]["assetClass"] == "ASSET_CLASS_COMMODITY"]
    if (len(matching) != 1 or matching[0]["currency"] != "USD"
            or matching[0]["bucket"] != "ASSET_PRICE_BUCKET_1M"):
        raise ValueError("Unexpected gold minute series.")
    prices, seen = {}, set()
    for candle in matching[0]["candles"]:
        t = candle["timestamp"]
        if not req["from"] <= t <= req["to"] or t+60 > observed:
            continue
        if t % 60 or t in seen:
            raise ValueError("Invalid or duplicate minute.")
        seen.add(t)
        if candle["tickCount"] > 0:
            px = float(candle["close"])
            if not math.isfinite(px) or px <= 0:
                raise ValueError("Invalid minute price.")
            prices[t+60] = px
    if not prices or observed-max(prices) > 120:
        raise Unavailable("no fresh published minute")
    returns = {t:math.log(prices[t]/prices[t-60]) for t in sorted(prices) if t-60 in prices}
    return returns, max(prices)


def check_times(c, observed, now):
    if not c["start"] <= observed <= now < c["end"] or now-observed > 15:
        raise ValueError("Gold quote is stale, future-dated or outside this contract.")
    if c["end"]-now < 60:
        raise ValueError("Final minute of the contract. Wait for the next hour.")


def book_sides(book, slug, now):
    if (book["marketSlug"] != slug or book["state"] != "MARKET_STATE_OPEN"
            or not 0 <= now-timestamp(book["transactTime"]) <= 60):
        raise ValueError("Stale, closed or mismatched book.")
    bids, asks = read_levels(book["bids"]), read_levels(book["offers"])
    bid, ask = max(px for px,_ in bids), min(px for px,_ in asks)
    if bid >= ask:
        raise ValueError("Locked or crossed book.")
    return [(ask, sum(q for px,q in asks if px == ask)),
            (1-bid, sum(q for px,q in bids if px == bid))]


def current_ml(c, cutoff, returns, sigma, probability):
    # The offline experiment was trained on :45 windows, not arbitrary horizons.
    if cutoff != c["end"]-900:
        raise Unavailable("requires the completed :45 minute")
    rows = read(DATA/"backtest"/"gold_1m.json")
    records = read(DATA/"backtest"/"gold_predictions.json")["records"]
    history_map = {r["end_ts"]:r["log_return_1m"] for r in rows
                   if r["log_return_1m"] is not None and r["end_ts"] <= c["start"]}
    past = [r for r in records if r["label"] is not None and "EWMA GBM" in r["p_up"]
            and r["window"]["end_ts"] <= c["start"]]
    if len(past) < WARMUP:
        raise Unavailable("too few historical labels")
    x = [features(r, history_map) for r in past]
    y = [r["label"]["outcome_up"] for r in past]
    sample = features({"window":{"cutoff_ts":cutoff}, "sigma_hourly":sigma,
                       "p_up":{"EWMA GBM":probability}}, returns)
    model = train(x, y, offset=np.asarray(x)[:,0])
    training = [row+[label] for row,label in zip(x,y)]
    # Select the same penalty by earlier walk-forward errors as the historical lab.
    losses = {k:0. for k in PENALTIES}
    for i in range(WARMUP, len(training)):
        for k in PENALTIES:
            losses[k] += (fit_predict(training[:i],x[i],k)-y[i])**2
    penalty = min(losses, key=lambda k:(losses[k],-k))
    return fit_predict(training,sample,penalty), predict(model,sample,sample[0]),len(y)


def distribution(name, prices, strike):
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("Invalid simulation result.")
    up = int(np.count_nonzero(prices >= strike))
    lo, median, hi = np.percentile(prices, [5, 50, 95])
    return dict(name=name, p=up/len(prices), paths=len(prices), up=up, median=median,
                mean=prices.mean(), sd=prices.std(), low=prices.min(),
                high=prices.max(), lo=lo, hi=hi)


def compute(c, spot, observed, minutes, hourly):
    hours = (c["end"] - observed)/3600
    strike = float(Decimal(str(c["strike"]))-Decimal(".005"))
    warnings = []
    try:
        if minutes is None:
            raise Unavailable("minute download unavailable")
        returns, cutoff = minute_returns(minutes, observed)
        sigma, _ = hourly_volatility(returns, cutoff)
        source = "Minute EWMA through "+utc(cutoff)
    except (ValueError, KeyError, TypeError) as exc:
        warnings.append("EWMA, Heston and current ML unavailable: "+str(exc))
        returns = None
        fallback = hourly()
        if not 0 <= observed-timestamp(fallback["as_of_utc"]) <= 7200:
            raise ValueError("Hourly fallback volatility is stale.")
        sigma = fallback["hourly_volatility"]
        source = "48-return hourly fallback through "+fallback["as_of_utc"]
    p, _ = digital_above(spot, strike, hours, sigma)
    # Exact GBM terminal law, one independent normal per endpoint.
    z = np.random.default_rng(42).standard_normal(GBM_PATHS)
    terminal = spot*np.exp(-.5*sigma*sigma*hours + sigma*math.sqrt(hours)*z)
    distributions = [distribution("GBM Monte Carlo", terminal, strike)]
    models = [("Analytical GBM",p),("GBM Monte Carlo",distributions[0]["p"])]
    if returns is not None:
        try:
            params, blocks = fit_heston(returns)
            final = simulate(spot, hours, sigma, paths=HESTON_PATHS, steps=240, seed=42, **params)
            name = f"Heston ({blocks} blocks)"
            distributions.append(distribution(name, final, strike))
            models.append((name,distributions[-1]["p"]))
        except (ValueError, ArithmeticError) as exc:
            warnings.append("Heston unavailable: "+str(exc))
        try:
            if abs(c["end"]-observed-900)>60:
                raise Unavailable("trained for ~15 minutes remaining only")
            linear, boosted, n = current_ml(c, cutoff, returns, sigma, p)
            models += [(f"L2 logistic (n={n})", linear), (f"Boosted trees (n={n})", boosted)]
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            warnings.append("ML estimate unavailable: "+str(exc))
    return dict(models=models, distributions=distributions, source=source, sigma=sigma,
                warnings=warnings)


def usd(x):
    return f"${x:,.2f}"


def render(c, spot, observed, now, result, book, replay, details=False):
    check_times(c, observed, now)
    if not details:
        mode = "REPLAY" if replay else "LIVE"
        lines = [
            f"Gold 1h  |  {mode}  |  {utc(now)}  |  {(c['end']-now)/60:.1f} min left",
            f"Spot {usd(spot)}    Target {usd(c['strike'])}",
        ]
        try:
            up, down = book_sides(book, c["slug"], now)
            lines.append(f"Ask  Up {usd(up[0])}    Down {usd(down[0])}  (before fees)")
        except (ValueError, KeyError, TypeError, InvalidOperation):
            lines.append("Quotes unavailable")
        lines.extend(["", f"{'Model':<16}{'Up':>8}{'Down':>9}"])
        for name, p in result["models"]:
            if name == "GBM Monte Carlo":
                continue  # The analytical row already gives the same model's probability.
            label = name.split(" (")[0].replace("Analytical GBM", "GBM")
            lines.append(f"{label:<16}{p:8.1%}{1-p:9.1%}")
        lines.extend(result["warnings"])
        return "\n".join(lines)
    mode = "ARCHIVE REPLAY | OFFLINE" if replay else "LIVE SNAPSHOT"
    lines = [f"\nGOLD  /  {mode}  /  READ ONLY", c["slug"],
             f"As of {utc(now)}   |   Expiry {utc(c['end'])}",
             f"Observed {utc(observed)}   |   {now-observed:.1f}s old at snapshot",
             f"Time left: {(c['end']-now)/60:.2f} min   |   Spot {usd(spot)}   |   Target {usd(c['strike'])}",
             "Up if the final cent-rounded price meets or exceeds the target.",
             f"{result['source']}   |   Hourly volatility {result['sigma']:.4%}",
             "\nESTIMATES   /   $1 payout, zero discount and carry",
             f"{'Model':<27} {'UP':>9} {'DOWN':>9} {'UP value':>11} {'DOWN value':>12}"]
    for name, p in result["models"]:
        lines.append(f"{name:<27} {p:9.3%} {1-p:9.3%} {('$%.4f'%p):>11} {('$%.4f'%(1-p)):>12}")
    for d in result["distributions"]:
        lines += [f"\n{d['name']}   /   {d['paths']:,} simulated final prices   /   "
                  f"{d['up']:,} Up, {d['paths']-d['up']:,} Down",
                  f"Mean {usd(d['mean'])}   Median {usd(d['median'])}   Standard deviation {usd(d['sd'])}",
                  f"5th to 95th percentile: {usd(d['lo'])} to {usd(d['hi'])}",
                  f"Sample minimum {usd(d['low'])}   Maximum {usd(d['high'])}"]
    lines.append("\nORDER BOOK   /   Analytical GBM minus cost for 10 shares, per share")
    try:
        if book is None:
            raise ValueError("No book returned.")
        sides = book_sides(book, c["slug"], now)
        lines.append("Book time: "+utc(timestamp(book["transactTime"])))
        base = result["models"][0][1]
        for side, prob, (px, qty) in zip(("UP","DOWN"),(base,1-base),sides):
            text = f"{side:<5} ask ${px:.4f}   size {qty:.2f}"
            if qty >= BOOK_SHARES:
                cost = px + standard_taker_fee(px, BOOK_SHARES)/BOOK_SHARES
                text += f"   est. cost ${cost:.4f}   gap {prob-float(cost):+.4f} USD"
            else:
                text += "   insufficient displayed size"
            lines.append(text)
        lines.append("One displayed fill assumed. Estimates exclude rebates and slippage.")
    except (ValueError, KeyError, TypeError, InvalidOperation) as exc:
        lines.append(f"Book unavailable: {exc}")
    lines += result["warnings"]
    lines.append("Model estimates only. No orders placed.")
    return "\n".join(lines)


def historical_scores():
    try:
        report = read(DATA/"ml"/"market_ml.json")
        last = report["forecasts"][-1]["id"]
        lines = [f"\nSAVED ML TEST   /   :45 minute-close proxies   /   last window {last}",
                 f"{'Model':<22} {'Hours':>6} {'Accuracy':>10} {'Brier':>9} {'Log loss':>10}"]
        for key, label in [("gbm","EWMA GBM"),("logistic","L2 logistic"),("boosted","Boosted trees")]:
            r = report["scores"][key]
            acc = "n/a" if r["accuracy"] is None else f"{r['accuracy']:.1%}"
            lines.append(f"{label:<22} {r['n']:6} {acc:>10} {r['brier']:9.5f} {r['log_loss']:10.5f}")
        return "\n".join(lines)
    except (OSError, KeyError, ValueError, IndexError, TypeError):
        return "\nSaved benchmark unavailable. Run the Gold: ML comparison task."


def archived(details=False):
    snap = read(DATA/"comparisons"/"20261030T074503034290Z.json")
    f = snap["forecast"]
    end = timestamp(f["deadline_utc"])
    c = dict(slug=f["contract_id"], start=end-3600, end=end, strike=float(f["contract_threshold"]))
    mins = read(DATA/"minute_history"/"20261030T074502329141Z.json")
    now = timestamp(snap["received_utc"])
    observed = timestamp(f["price_observed_utc"])
    check_times(c, observed, now)
    result = compute(c, f["spot"], observed, mins, lambda: {
        "as_of_utc":f["volatility_as_of_utc"],"hourly_volatility":f["hourly_volatility"]})
    return render(c, f["spot"], observed, now, result, snap["order_book"]["marketData"], True, details)


def live(details=False):
    c = discover(time.time())
    try:
        minutes = history("1M", 60, 48*3600)
    except (OSError, ValueError):
        minutes = None
    tick = get_gold_price()
    observed, spot = tick["timestamp"], tick["price"]
    check_times(c, observed, time.time())
    result = compute(c, spot, observed, minutes,
                     lambda: volatility_from_history(history("1H", 3600, 90*86400)))
    try:
        book = get("markets/"+quote(c["slug"], safe="")+"/book")["marketData"]
    except (OSError, ValueError, KeyError):
        book = None
    return render(c, spot, observed, time.time(), result, book, False, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="Repeat every 30s after each request")
    mode.add_argument("--replay", action="store_true", help="Use the saved October 30 example only")
    parser.add_argument("--details", action="store_true", help="Include simulation statistics, fees and backtest")
    args = parser.parse_args()
    while True:
        try:
            print(archived(args.details) if args.replay else live(args.details), flush=True)
            if args.details:
                print(historical_scores(), flush=True)
            status = 0
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError, URLError) as exc:
            mode_name = "REPLAY" if args.replay else "LIVE"
            print(f"\n{mode_name} REPORT UNAVAILABLE | {utc(time.time())}\n{exc}")
            print("No forecast shown. No orders placed.")
            if not args.replay:
                print("Run python run.py for the offline replay.")
            status = 1
        if not args.watch:
            return status
        print("\nNext request in 30 seconds. Ctrl+C stops monitoring.", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
