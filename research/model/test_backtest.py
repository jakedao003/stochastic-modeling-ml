"""Offline tests. Run with python -m unittest -v test_backtest."""
import json
import math
import unittest

import numpy as np
from heston import simulate

from backtest import replay
from build_windows import SOURCE, build_windows
from metrics import score, summarize
from walk_forward import Unavailable, fit_heston, hourly_volatility


def hour():
    return [dict(end_ts=i * 60, tick_count=1, close_usd=100.0, log_return_1m=0.0)
            for i in range(61)]


class TestWindows(unittest.TestCase):
    def test_clock_boundaries_and_tie(self):
        rows = hour()
        rows[45]["close_usd"] = 101
        windows, labels, skipped = build_windows(rows)
        self.assertEqual((len(windows), skipped), (1, 0))
        w = windows[0]
        self.assertEqual((w["cutoff_ts"], w["end_ts"]), (2700, 3600))
        self.assertEqual(w["spot_usd"], 101)
        self.assertEqual(labels[w["id"]]["outcome_up"], 1)
        self.assertNotIn("final_usd", w)

    def test_carried_cutoff_blocks_forecast(self):
        rows = hour()
        rows[45]["tick_count"] = 0
        self.assertEqual(build_windows(rows), ([], {}, 1))

    def test_future_gap_only_removes_label(self):
        rows = hour()
        del rows[51]
        windows, labels, skipped = build_windows(rows)
        self.assertEqual((len(windows), labels, skipped), (1, {}, 0))

    def test_duplicate_minute(self):
        with self.assertRaises(ValueError):
            build_windows(hour() + hour()[:1])


class TestForecasts(unittest.TestCase):
    def test_constant_variance_matches_gbm(self):
        rng = np.random.default_rng(42)
        dt = 0.25 / 15
        sigma = 0.002
        z = rng.standard_normal((15, 256)).sum(axis=0)
        expected = 3980.65 * np.exp(-0.5 * sigma**2 * 0.25 + sigma * np.sqrt(dt) * z)
        prices = simulate(3980.65, 0.25, sigma, paths=256, steps=15, seed=42, xi=0)
        np.testing.assert_allclose(prices, expected, rtol=1e-12)

    def test_warmup_and_undefined_fit(self):
        with self.assertRaisesRegex(Unavailable, "insufficient_baseline"):
            hourly_volatility({}, 2700)
        with self.assertRaisesRegex(Unavailable, "too_few"):
            fit_heston({})

    def test_metrics(self):
        stats = score([(0.5, 1), (0.5, 0)])
        self.assertEqual(stats["brier"], 0.25)
        self.assertAlmostEqual(stats["log_loss"], math.log(2))
        self.assertIsNone(stats["accuracy"])
        self.assertTrue(math.isfinite(score([(0, 1)])["log_loss"]))
        self.assertIsNone(score([]))

    def test_no_shared_windows(self):
        rows = hour()
        result = summarize(replay(rows, *build_windows(rows)))
        self.assertEqual(result["shared_windows"], 0)
        self.assertIsNone(result["shared_scores"]["EWMA GBM"])
        self.assertEqual(result["all_available_scores"]["50/50"]["n"], 1)

    @unittest.skipUnless(SOURCE.exists(), "No local minute archive")
    def test_october_replay_ignores_future_data(self):
        rows = json.loads(SOURCE.read_text(encoding="utf-8"))
        key = "2026-10-30T07:00:00+00:00"
        def run():
            windows, labels, _ = build_windows(rows)
            selected = [w for w in windows if w["id"] == key]
            if not selected or key not in labels:
                self.skipTest("October replay unavailable")
            return replay(rows, selected, labels, 0, paths=256, steps=30)["records"][0]

        before = run()
        self.assertIn("Calibrated Heston", before["p_up"])
        cutoff = before["window"]["cutoff_ts"]
        for row in rows:
            if row["end_ts"] > cutoff:
                row["close_usd"] = before["window"]["threshold_usd"] + (
                    -1 if before["label"]["outcome_up"] else 1
                )
                row["log_return_1m"] = 0.07
        after = run()
        self.assertNotEqual(before.pop("label"), after.pop("label"))
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
