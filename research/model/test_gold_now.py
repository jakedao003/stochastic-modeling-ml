"""Offline checks covering the command's live path with archived API responses."""
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import gold_now as g


class GoldReport(unittest.TestCase):
    def setUp(self):
        self.snap = g.read(g.DATA/"comparisons"/"20261030T074503034290Z.json")
        self.f = self.snap["forecast"]
        self.slug = self.f["contract_id"]
        self.now = g.timestamp(self.snap["received_utc"])
        self.obs = g.timestamp(self.f["price_observed_utc"])
        self.mins = g.read(g.DATA/"minute_history"/"20261030T074502329141Z.json")
        self.market = {"slug":self.slug, "active":True, "closed":False,
                       "description":self.f["contract_rules"], "assetPriceTerms":{
            "asset":{"symbol":"gold","assetClass":"ASSET_CLASS_COMMODITY"},
            "marketType":"ASSET_PRICE_MARKET_TYPE_UP_DOWN", "horizon":"1h",
            "windowStart":"2026-10-30T07:00:00Z","windowEnd":self.f["deadline_utc"],
            "priceDecimals":2,"priceToBeat":{"currency":"USD","value":"3982.87"}}}
        self.c = g.contract(self.market, self.slug, self.now)

    def test_full_live_path_with_recorded_prices(self):
        tick = {"timestamp":self.obs,"price":self.f["spot"]}
        responses = [{"market":self.market},self.mins["response"],self.snap["order_book"]]
        with patch.object(g, "get", side_effect=responses), patch.object(g.time,"time",return_value=self.now), \
             patch.object(g,"get_gold_price",return_value=tick):
            text = g.live(details=True)
        for expected in ("LIVE SNAPSHOT","1,000,000","$3,982.87","Heston","L2 logistic",
                         "Boosted trees","$0.3960","$0.7340","Standard deviation"):
            self.assertIn(expected,text)
        self.assertNotIn("unavailable",text)

    def test_compact_replay(self):
        text = g.archived()
        for expected in ("REPLAY", "Spot $3,980.65", "Target $3,982.87",
                         "Up $0.38", "Down $0.72", "Heston", "Boosted trees"):
            self.assertIn(expected, text)
        self.assertNotIn("Standard deviation", text)
        self.assertLessEqual(len(text.splitlines()), 10)

    def test_no_market_does_not_replay(self):
        missing = HTTPError("test",404,"No market",{},None)
        with patch.object(g,"get",side_effect=[missing, {"events":[]}]), \
             patch.object(g,"archived") as replay:
            with self.assertRaisesRegex(ValueError,"0 active"):
                g.live()
            replay.assert_not_called()

    def test_reject_invalid_terms(self):
        for k,v in [("closed", True), ("active",False), ("description","changed rules")]:
            with self.assertRaises(ValueError):
                g.contract(dict(self.market,**{k:v}),self.slug,self.now)

    def test_freshness_and_rollover(self):
        for t in (self.obs-1,self.obs+16,self.c["end"]+1):
            with self.assertRaises(ValueError):
                g.check_times(self.c,self.obs,t)
        with self.assertRaises(ValueError):
            g.check_times(self.c,self.c["end"]-45,self.c["end"]-40)

    def test_book_rejected(self):
        book = self.snap["order_book"]["marketData"]
        with self.assertRaises(ValueError):
            g.book_sides(book,"other",self.now)
        with self.assertRaises(ValueError):
            g.book_sides(book,self.slug,self.now+90)

    def test_gap_and_future_minutes(self):
        series = self.mins["response"]["series"][0]
        t = int(self.obs)//60*60
        for row in series["candles"]:
            if row["timestamp"] == t-120:
                row["tickCount"]=0
        returns,latest = g.minute_returns(self.mins,self.obs)
        self.assertEqual(latest,t)
        self.assertNotIn(t-60,returns)
        self.assertNotIn(t,returns)
        self.assertLessEqual(max(returns), self.obs)

    def test_ml_horizon(self):
        with self.assertRaises(g.Unavailable):
            g.current_ml(self.c, self.c["end"]-1800, {}, .01, .4)

    def test_hourly_fallback(self):
        with patch.object(g,"GBM_PATHS",1000):
            r = g.compute(self.c, 3980, self.obs, None,
                          lambda:dict(hourly_volatility=.003,as_of_utc="2026-10-30T07:00:00Z"))
        self.assertIn("fallback", r["source"])
        self.assertEqual(len(r["models"]),2)
        with self.assertRaises(ValueError):
            g.compute(self.c,3980,self.obs,None,
                      lambda:dict(hourly_volatility=.003,as_of_utc="2026-10-29T07:00:00Z"))


if __name__ == "__main__":
    unittest.main()
