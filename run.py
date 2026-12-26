"""Gold forecasts and backtests."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "research" / "model"
DATA = MODEL / "data"
SAMPLES = ROOT / "samples"


def write_sample(folder, name, value):
    if Path(name).name != name or not name.endswith(".json"):
        raise ValueError("Invalid sample filename")
    path = DATA / folder / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False)


def unpack():
    with (SAMPLES / "gold.csv").open(newline="", encoding="utf-8") as stream:
        candles = [dict(timestamp=int(r["timestamp"]), close=r["close"],
                        tickCount=int(r["tickCount"])) for r in csv.DictReader(stream)]
    sample = json.loads((SAMPLES / "replay.json").read_text(encoding="utf-8"))
    for name, received, start, end in sample["ranges"]:
        request = {"assets": "commodity:gold", "bucket": "ASSET_PRICE_BUCKET_1M",
                   "from": start, "to": end}
        series = dict(asset=dict(symbol="gold", assetClass="ASSET_CLASS_COMMODITY"),
                      currency="USD", bucket=request["bucket"],
                      candles=[r for r in candles if start <= r["timestamp"] <= end])
        write_sample("minute_history", name, dict(downloaded_utc=received, request=request,
                                                 response=dict(series=[series])))
    for name, value in sample["books"].items():
        write_sample("comparisons", name, value)
    for name, value in sample["forecasts"].items():
        write_sample("forecasts", name, value)
    labels = [dict(contract_id=slug, outcome_up=y, status="SCORED",
                   settlement_response=dict(slug=slug, settlement=y))
              for slug, y in sample["outcomes"].items()]
    write_sample("evaluations", "00000000-sample.json", labels)


def execute(*args, quiet=False):
    cmd = [sys.executable, "-B", *args]
    result = subprocess.run(cmd, cwd=MODEL, stdout=subprocess.PIPE if quiet else None)
    if result.returncode:
        if result.stdout:
            sys.stdout.buffer.write(result.stdout)
        raise SystemExit(result.returncode)


def prepare(force=False, skip_ml=False):
    verbose = force
    unpack()
    if force or not all((DATA / "backtest" / name).exists()
                        for name in ("gold_1m.json", "gold_predictions.json")):
        print("Building forecasts...", flush=True)
        execute("build_dataset.py", quiet=not force)
        execute("backtest.py", quiet=not force)
        force = True
    if not skip_ml and (force or not (DATA / "ml" / "market_ml.json").exists()):
        execute("run_ml.py", quiet=not verbose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="replay",
                        choices=["replay", "live", "watch", "ml", "backtest", "dashboard", "test"])
    parser.add_argument("--details", action="store_true", help="Expand the market snapshot")
    args = parser.parse_args()
    mode = args.mode
    options = ["--details"] if args.details else []
    if mode in ("live", "watch"):
        execute("gold_now.py", *(["--watch"] if mode == "watch" else []), *options)
        return
    prepare(force=mode == "backtest", skip_ml=mode == "ml")
    if mode == "replay":
        execute("gold_now.py", "--replay", *options)
    elif mode == "ml":
        execute("run_ml.py")
    elif mode == "dashboard":
        execute("gold_lab.py")
    elif mode == "test":
        execute("-m", "unittest", "discover", "-v")


if __name__ == "__main__":
    main()
