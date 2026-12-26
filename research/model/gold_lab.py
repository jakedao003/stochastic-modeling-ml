"""Render the replay and paper ledger."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np
import build_windows
from gold_ml import experiment
from metrics import RESULTS, save, summarize
from paper import load_data, replay_books

ROOT = Path(__file__).resolve().parent
REPORT = RESULTS.parent / "gold_lab.json"
PAGE = ROOT / "gold.html"


def landscape(record):
    """Heston return distribution through 15 minutes, in dollars from spot."""
    w = record["window"]
    spot = w["spot_usd"]
    args = record["heston"]
    draws, steps = 25000, 240
    rng = np.random.default_rng(record["seed"])
    extra = np.random.default_rng([record["seed"], 1])
    v = np.full(draws, record["sigma_hourly"]**2)
    prices = np.full(draws, float(spot))
    dt = 0.25 / steps
    width = spot * record["sigma_hourly"] * .5 * 4.5
    # Fixed price bins for every time slice. Smoothing is visual only.
    edges = np.linspace(spot-width, spot+width, 102)
    grid, chance = [], []
    for i in range(steps):
        a = rng.standard_normal(draws)
        b = args["rho"]*a + np.sqrt(1-args["rho"]**2)*extra.standard_normal(draws)
        pos = np.maximum(v, 0)
        scale = np.sqrt(pos*dt)
        prices *= np.exp(-.5*dt*pos + scale*a)
        v += args["kappa"]*(args["theta"]-pos)*dt + args["xi"]*scale*b
        if (i+1) % 4 == 0:
            counts = np.histogram(prices, edges)[0]
            grid.append(np.convolve(counts, [1,4,6,4,1], "same").tolist())
            chance.append(float(np.mean(prices >= w["threshold_usd"]-.005)))
    return dict(grid=grid, chance=chance, halfspan=width, paths=draws,
                spot=spot, cutoff=w["threshold_usd"]-.005, utc=w["cutoff_utc"],
                end=record["label"]["final_usd"], params=args)


def build():
    rows = json.loads(build_windows.SOURCE.read_text(encoding="utf-8"))
    run = json.loads(RESULTS.read_text(encoding="utf-8"))
    stats = summarize(run)
    valid = [r for r in run["records"] if r["status"] == "ok" and r["label"]]
    if not valid:
        raise ValueError("The demo needs at least one calibrated window with a label.")
    example = next((r for r in valid if r["window"]["id"].startswith("2026-10-30T07:")), valid[-1])
    paper = replay_books(*load_data())
    ml = experiment(run["records"], rows)
    report = dict(stats=stats, paper=paper, ml=ml, minutes=len(rows),
                  built=datetime.now(timezone.utc).isoformat(), surface=landscape(example))
    save(REPORT, report)
    template = (ROOT/"chart.html").read_text(encoding="utf-8")
    data = json.dumps(report, allow_nan=False, separators=(",",":")).replace("<", chr(92)+"u003c")
    html = template.replace("__SIMULATION_DATA__", data)
    tmp = PAGE.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(PAGE)
    print(f"Paper only | {paper['snapshots']} books | {paper['settled']} settled "
          f"| simulated P&L {paper['pnl']:+.2f} USD")

    print("Open", PAGE, flush=True)


def run_script(name):
    result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT/(name+".py"))], cwd=ROOT,
                            capture_output=True, text=True, timeout=240,
                            encoding="utf-8", errors="replace")
    print(result.stdout[-500:], flush=True)
    if result.returncode or "Stopped:" in result.stdout:
        raise RuntimeError(f"{name} failed. {result.stderr[-400:]}")


def capture():
    """Collect one market snapshot."""
    for name in ("download_prices", "find_market", "download_minutes", "minute_features",
                 "estimate_market", "compare_market"):
        run_script(name)


class PageHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/version":
            body = str(PAGE.stat().st_mtime_ns).encode()
            kind = "text/plain"
        elif self.path == "/":
            body = PAGE.read_bytes()
            kind = "text/html"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def watch():
    with ThreadingHTTPServer(("127.0.0.1", 8787), PageHandler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        print("Local dashboard http://127.0.0.1:8787/ | Stop with Ctrl+C", flush=True)
        previous = None
        while True:
            t = datetime.now(timezone.utc)
            minute = t.strftime("%Y%m%d%H%M")
            if minute != previous and t.minute in (6, 45):
                previous = minute
                try:
                    if t.minute == 45:
                        capture()
                    else:
                        run_script("evaluate")
                    build()
                except Exception as error:
                    print("Update failed. Last successful report retained.", error, flush=True)
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild historical backtest first")
    parser.add_argument("--watch", action="store_true", help="Public reads and local paper monitor")
    options = parser.parse_args()
    if options.rebuild:
        run_script("build_dataset")
        run_script("backtest")
    build()
    if options.watch:
        try:
            watch()
        except KeyboardInterrupt:
            print("Paper monitor stopped.")
