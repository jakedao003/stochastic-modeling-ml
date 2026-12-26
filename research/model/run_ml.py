"""Compare walk-forward forecasts."""
import json
from pathlib import Path
import numpy as np

from boost import predict, train
from gold_ml import experiment, features, WARMUP
from metrics import RESULTS, score, save
from build_windows import SOURCE


def compare(records, rows):
    linear = experiment(records, rows)
    linear_by_id = {r["id"]: r for r in linear["forecasts"]}
    ret = {r["end_ts"]: r["log_return_1m"] for r in rows if r["log_return_1m"] is not None}
    x, y, forecasts, seen = [], [], [], set()
    previous_end = 0
    for record in sorted(records, key=lambda r: r["window"]["cutoff_ts"]):
        w = record["window"]
        if record["label"] is None or "EWMA GBM" not in record["p_up"]:
            continue
        if w["id"] in seen or previous_end > w["cutoff_ts"] or w["cutoff_ts"] >= w["end_ts"]:
            raise ValueError("Duplicate, invalid or overlapping market windows")
        seen.add(w["id"])
        previous_end = w["end_ts"]
        sample = features(record, ret)
        if len(x) >= WARMUP:
            # Base log odds occupy column zero. Learn only the residual correction.
            model = train(x, y, offset=np.asarray(x)[:, 0])
            prob = predict(model, sample, sample[0])
            base = float(record["p_up"]["EWMA GBM"])
            item = linear_by_id[w["id"]]
            forecasts.append(dict(id=w["id"], train_n=len(x), gbm=base,
                                  logistic=item["ml"], boosted=prob,
                                  outcome=record["label"]["outcome_up"]))
        x.append(sample)
        y.append(record["label"]["outcome_up"])
    if not forecasts:
        raise ValueError(f"Need more than {WARMUP} labeled GBM observations")
    scores = {name: score([(r[name], r["outcome"]) for r in forecasts])
              for name in ("gbm", "logistic", "boosted")}
    return dict(sample="historical minute-close proxy", training_start=WARMUP,
                model="12 depth-2 Newton trees, eta 0.1, L2 3, minimum leaf 8",
                scores=scores, forecasts=forecasts)


def run(output):
    if not RESULTS.is_file() or not SOURCE.is_file():
        raise FileNotFoundError("Run build_dataset.py and backtest.py first")
    records = json.loads(RESULTS.read_text(encoding="utf-8"))["records"]
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    report = compare(records, rows)
    save(output/"market_ml.json", report)
    print("\nGOLD  /  Walk-forward comparison  /  Historical price proxies")
    print(f"{WARMUP} initial labels. Every model uses the same later windows.")
    print(f"{'Model':<22} {'Hours':>6} {'Brier':>10} {'Log loss':>11} {'Accuracy':>10}")
    for key, label in [("gbm","EWMA GBM"),("logistic","L2 logistic"),("boosted","Boosted trees")]:
        s = report["scores"][key]
        acc = "n/a" if s["accuracy"] is None else f"{s['accuracy']:.1%}"
        print(f"{label:<22} {s['n']:6} {s['brier']:10.5f} {s['log_loss']:11.5f} {acc:>10}")
    return report


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "data" / "ml"
    output.mkdir(parents=True, exist_ok=True)
    run(output)
