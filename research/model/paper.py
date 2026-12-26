"""Offline, deterministic quote replay. There is no authenticated order route."""
import json
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path
from statistics import mean, stdev

from compare_market import read_levels
from fees import standard_taker_fee, TAKER_COEFFICIENT

DATA = Path(__file__).resolve().parent / "data"
START = D("1000")
MAX_SHARES = 10
BUFFER = D("0.01")
MAX_FRACTION = D("0.01")


def when(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Missing timezone")
    return t


def decide(snapshot, cash, buffer=BUFFER):
    """All inputs must have been observable when the book was received."""
    f = snapshot["forecast"]
    book = snapshot["order_book"]["marketData"]
    received = when(snapshot["received_utc"])
    made, observed = map(when, (f["forecast_generated_utc"], f["price_observed_utc"]))
    if (book["marketSlug"] != f["contract_id"] or
            book["state"] != "MARKET_STATE_OPEN" or
            not f["contract_id"].startswith("cpausp-gold-updown-1h-")):
        raise ValueError("Wrong contract or state")
    if not (observed <= made <= received and (received - observed).total_seconds() <= 15
            and 0 <= (received - when(book["transactTime"])).total_seconds() <= 60
            and 60 <= (when(f["deadline_utc"]) - received).total_seconds() <= 3600):
        raise ValueError("Stale or inconsistent timestamps")
    p = D(str(f["risk_neutral_probability_up"]))
    if not p.is_finite() or not 0 <= p <= 1 or buffer < 0:
        raise ValueError("Invalid model input")
    bids, offers = read_levels(book["bids"]), read_levels(book["offers"])
    bid, ask = max(x for x, _ in bids), min(x for x, _ in offers)
    if bid >= ask:
        raise ValueError("Locked or crossed")
    result = dict(up_bid=float(bid), up_ask=float(ask), p_up=float(p),
                  action="SKIP", reason="No positive margin", sides={})
    candidates = []
    for side, prob, px, depth in [
        ("UP", p, ask, sum(q for x, q in offers if x == ask)),
        ("DOWN", 1-p, 1-bid, sum(q for x, q in bids if x == bid)),
    ]:
        quote = result["sides"][side] = dict(ask=float(px), depth=float(depth))
        for n in range(min(int(depth), MAX_SHARES), 0, -1):
            fee = standard_taker_fee(px, n)
            cost = (px + buffer) * n + fee
            if cost > cash * MAX_FRACTION:
                continue
            margin = prob - cost / n
            quote.update(shares=n, fee=float(fee), cost=float(cost),
                         margin=float(margin), expected_net=float(margin*n))
            if margin > 0:
                candidates.append((margin*n, side, quote))
            break
    if candidates:
        _, side, quote = max(candidates)
        result.update(action=side, reason="Positive simulated margin", **quote)
    elif not any("shares" in s for s in result["sides"].values()):
        result["reason"] = "No affordable size"
    return result


def load_data(data=DATA):
    outcomes = {}
    for path in sorted((data/"evaluations").glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row["status"] != "SCORED":
                continue
            key, y = row["contract_id"], row["outcome_up"]
            if (y not in (0, 1) or row["settlement_response"]["slug"] != key
                    or outcomes.setdefault(key, y) != y):
                raise ValueError(f"Invalid or conflicting settlement for {key}")
    snapshots = [json.loads(p.read_text(encoding="utf-8"))
                 for p in sorted((data/"comparisons").glob("*.json"))]
    return snapshots, outcomes


def replay_books(snapshots, outcomes, buffer=BUFFER):
    """First valid snapshot per hourly contract. Reserve cost until settlement."""
    cash = peak = START
    drawdown = D(0)
    trades, seen, ledger, returns = [], set(), [], []
    rejected = duplicates = 0
    for s in sorted(snapshots, key=lambda s: when(s["received_utc"])):
        key = s["forecast"]["contract_id"]
        if key in seen:
            duplicates += 1
            continue
        try:
            row = decide(s, cash, buffer)
        except ValueError:
            rejected += 1
            continue
        seen.add(key)
        row.update(contract=key, received=s["received_utc"], outcome=outcomes.get(key))
        if row["action"] != "SKIP":
            cost = D(str(row["cost"]))
            cash -= cost
            if row["outcome"] is None:
                row["reason"] = "Pending settlement"
            else:
                won = (row["action"] == "UP") == bool(row["outcome"])
                payout = D(row["shares"]) if won else D(0)
                pnl = payout - cost
                cash += payout
                row.update(payout=float(payout), pnl=float(pnl), exit_price=int(won))
                trades.append(row)
                equity = START + sum(D(str(t["pnl"])) for t in trades)
                returns.append(float(pnl / (equity - pnl)))
                peak = max(peak, equity)
                drawdown = max(drawdown, (peak - equity)/peak)
        row["free_cash"] = float(cash)
        ledger.append(row)
    net = sum(D(str(t["pnl"])) for t in trades)
    return dict(model="Saved original forecast", starting_cash=float(START),
                coefficient=str(TAKER_COEFFICIENT), max_shares=MAX_SHARES,
                risk_cap=float(MAX_FRACTION), buffer=float(buffer),
                snapshots=len(snapshots), rejected=rejected, duplicates=duplicates,
                pending=sum(r["reason"] == "Pending settlement" for r in ledger),
                settled=len(trades), wins=sum(r["pnl"] > 0 for r in trades),
                fees=sum(t["fee"] for t in trades), pnl=float(net), cash=float(cash),
                total_return=float(net/START), max_drawdown=float(drawdown),
                mean_over_sd=mean(returns)/stdev(returns) if len(returns) >= 30 and stdev(returns) else None,
                ledger=ledger)


if __name__ == "__main__":
    print(json.dumps(replay_books(*load_data()), indent=2))
