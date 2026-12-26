"""Score saved historical forecasts without rerunning the simulations."""
import json
from math import isfinite, log, log1p
from statistics import mean

from build_windows import FOLDER

RESULTS = FOLDER / "gold_predictions.json"
SUMMARY = FOLDER / "gold_metrics.json"
MODELS = ("50/50", "EWMA GBM", "Default Heston", "Calibrated Heston")
EPS = 1e-12


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def score(pairs):
    if not pairs:
        return None
    brier, losses, hits = [], [], []
    for p, y in pairs:
        if not isfinite(p) or not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("Invalid forecast or outcome")
        brier.append((p - y) ** 2)
        clipped = max(EPS, min(1 - EPS, p))
        losses.append(-log(clipped) if y else -log1p(-clipped))
        if p != 0.5:
            hits.append(int((p > 0.5) == bool(y)))
    return {
        "n": len(pairs), "brier": mean(brier), "log_loss": mean(losses),
        "direction_calls": len(hits), "accuracy": mean(hits) if hits else None,
    }


def summarize(run):
    labeled = [r for r in run["records"] if r["label"] is not None]
    shared = [r for r in labeled if all(m in r["p_up"] for m in MODELS)]
    # A direction-only benchmark. It has no probability to score with Brier.
    correct = sum(
        (r["window"]["spot_usd"] >= r["window"]["threshold_usd"])
        == bool(r["label"]["outcome_up"]) for r in shared
    )

    def table(rows):
        return {
            m: score([(r["p_up"][m], r["label"]["outcome_up"])
                      for r in rows if m in r["p_up"]])
            for m in MODELS
        }

    return {
        "mode": run["mode"], "settings": run["settings"], "counts": run["counts"],
        "shared_windows": len(shared), "shared_scores": table(shared),
        "direction_at_45": {"correct": correct, "n": len(shared),
                            "accuracy": correct / len(shared) if shared else None},
        "all_available_scores": table(labeled), "log_loss_clip": EPS,
    }


def report(run):
    result = summarize(run)
    save(SUMMARY, result)
    print("\nGOLD BACKTEST | minute-close proxy | no orders")
    for key, value in result["counts"].items():
        print(f"{key.replace('_', ' ').capitalize()}: {value}")
    print(f"\nSame {result['shared_windows']} windows for every model")
    print(f"{'Model':<20} {'Brier':>9} {'Log loss':>10} {'Accuracy':>10} {'Calls':>7}")
    for name, stats in result["shared_scores"].items():
        if stats is None:
            print(f"{name:<20} No shared observations")
            continue
        acc = stats["accuracy"]
        accuracy = "n/a" if acc is None else f"{acc:.1%}"
        print(f"{name:<20} {stats['brier']:>9.5f} {stats['log_loss']:>10.5f}"
              f" {accuracy:>10} {stats['direction_calls']:>7}")
    benchmark = result["direction_at_45"]
    if benchmark["n"]:
        print(f"Keeping the direction at :45 got {benchmark['correct']}/{benchmark['n']} "
              f"correct ({benchmark['accuracy']:.1%}).")
    print("Lower Brier and log loss are better. Model accuracy excludes 50% ties.")
    print("Research only. Scores measure forecasts and exclude trading costs and P&L.")
    print("Saved:", SUMMARY)
    return result


if __name__ == "__main__":
    if not RESULTS.exists():
        raise SystemExit("Run backtest.py first.")
    report(json.loads(RESULTS.read_text(encoding="utf-8")))
