import json
import unittest

import numpy as np
import boost
import run_ml
from build_windows import SOURCE
from metrics import RESULTS


class LearningTests(unittest.TestCase):
    def test_boosting_separates_simple_signal(self):
        x = [[i] for i in range(32)]
        y = [int(i >= 16) for i in range(32)]
        model = boost.train(x, y)
        self.assertLess(boost.predict(model, [15]), .5)
        self.assertGreater(boost.predict(model, [16]), .5)
        self.assertEqual(model, boost.train(x, y))

    def test_no_leakage_from_later_labels_or_candles(self):
        records = [r for r in json.loads(RESULTS.read_text())["records"]
                   if "EWMA GBM" in r["p_up"] and r["label"]][:32]
        rows = json.loads(SOURCE.read_text())
        original = run_ml.compare(records, rows)["forecasts"][0]
        cutoff = records[30]["window"]["cutoff_ts"]
        for r in rows:
            if r["end_ts"] > cutoff:
                r["log_return_1m"] = -.2
        for r in records[30:]:
            r["label"]["outcome_up"] ^= 1
        changed = run_ml.compare(records, rows)["forecasts"][0]
        self.assertNotEqual(original.pop("outcome"), changed.pop("outcome"))
        self.assertEqual(original, changed)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            boost.train([[1],[np.nan]], [1,0])
        with self.assertRaises(ValueError):
            run_ml.compare([], [])
