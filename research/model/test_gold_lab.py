"""Replay and paper trading tests."""
import json
import unittest
from copy import deepcopy
from decimal import Decimal
from unittest.mock import patch

import gold_lab
from gold_ml import experiment
from paper import decide, replay_books, START


def quote():
    def level(px):
        return {"px": {"currency": "USD", "value": px}, "qty": "12"}
    key = "cpausp-gold-updown-1h-2026-10-30-0700z"
    now = "2026-10-30T07:45:00+00:00"
    return {
        "received_utc": now, "forecast": {
            "forecast_generated_utc": now, "price_observed_utc": now,
            "deadline_utc": "2026-10-30T08:00:00+00:00",
            "contract_id": key, "risk_neutral_probability_up": 0.85},
        "order_book": {"marketData": {
            "state": "MARKET_STATE_OPEN", "marketSlug": key, "transactTime": now,
            "bids": [level("0.45")], "offers": [level("0.55")]}}
    }


class TestLedger(unittest.TestCase):
    def test_settlement_never_changes_side(self):
        q = quote()
        key = q["forecast"]["contract_id"]
        win, loss = [replay_books([q], {key: y}) for y in (1, 0)]
        self.assertEqual(win["ledger"][0]["action"], "UP")
        self.assertEqual(loss["ledger"][0]["action"], "UP")
        self.assertEqual(loss["pnl"], -5.77)
        self.assertEqual(win["pnl"], 4.23)
        self.assertEqual(loss["max_drawdown"], 0.00577)

    def test_pending_reserves_cash_and_deduplicates(self):
        q = quote()
        r = replay_books([q,q], {})
        self.assertEqual((r["pending"], r["duplicates"], r["pnl"]), (1,1,0))
        self.assertEqual(r["cash"], 994.23)
        self.assertIsNone(r["mean_over_sd"])

    def test_down_depth_and_cap(self):
        q = quote()
        q["forecast"]["risk_neutral_probability_up"] = 0.1
        q["order_book"]["marketData"]["bids"][0]["qty"] = "3.5"
        r = decide(q, START)
        self.assertEqual((r["action"], r["shares"], r["ask"]), ("DOWN", 3, .55))
        self.assertEqual(decide(q, Decimal("100"))["shares"], 1)
        self.assertEqual(decide(q, Decimal("1"))["action"], "SKIP")

    def test_no_margin(self):
        q = quote()
        q["forecast"]["risk_neutral_probability_up"] = 0.57
        self.assertEqual(decide(q, START)["action"], "SKIP")

    def test_bad_quotes(self):
        for attr, val in [("marketSlug","other"),("state","closed"),
                          ("transactTime","2026-10-30T07:41:00Z")]:
            q = quote()
            q["order_book"]["marketData"][attr] = val
            self.assertEqual(replay_books([q], {})["rejected"], 1)

    def test_no_action_on_crossed_book(self):
        q = quote()
        q["order_book"]["marketData"]["offers"][0]["px"]["value"] = "0.43"
        with self.assertRaises(ValueError):
            decide(q, START)


class TestLab(unittest.TestCase):
    def test_stop_on_collector_failure(self):
        with patch("gold_lab.run_script", side_effect=RuntimeError("offline")) as mock:
            with self.assertRaises(RuntimeError):
                gold_lab.capture()
            self.assertEqual(mock.call_count, 1)

    def test_no_leakage_from_test_labels(self):
        records = json.loads(gold_lab.RESULTS.read_text())["records"]
        rows = json.loads(gold_lab.build_windows.SOURCE.read_text())
        x = experiment(records, rows)["forecasts"]
        if not x:
            self.skipTest("Need more observations")
        copy = deepcopy(records)
        for r in copy:
            if r["label"] and r["window"]["id"] >= x[0]["id"]:
                r["label"]["outcome_up"] ^= 1
        y = experiment(copy, rows)["forecasts"]
        self.assertNotEqual(x[0]["outcome"], y[0]["outcome"])
        self.assertEqual(x[0]["ml"], y[0]["ml"])

    def test_visual_matches_engine(self):
        import numpy as np
        from heston import simulate
        rows = json.loads(gold_lab.RESULTS.read_text())["records"]
        r = next(row for row in rows if row["status"] == "ok" and row["label"])
        s = gold_lab.landscape(r)
        prices = simulate(s["spot"], .25, r["sigma_hourly"], paths=s["paths"],
                          seed=r["seed"], steps=240, **r["heston"])
        self.assertEqual(s["chance"][-1], np.mean(prices >= s["cutoff"]))
        self.assertEqual(len(s["grid"]), 60)
        self.assertTrue(all(len(g) == 101 for g in s["grid"]))


if __name__ == "__main__":
    unittest.main()
