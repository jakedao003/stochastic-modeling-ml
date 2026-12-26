import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def parse_time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))

    if parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone.")

    return parsed


def main():
    files = sorted((ROOT / "data" / "forecasts").glob("*.json"))

    if not files:
        raise ValueError("No saved forecasts found.")

    # Keep one forecast per contract: the earliest valid one.
    selected = {}

    for path in files:
        forecast = json.loads(path.read_text(encoding="utf-8"))

        created = parse_time(forecast["forecast_generated_utc"])
        observed = parse_time(forecast["price_observed_utc"])
        deadline = parse_time(forecast["deadline_utc"])
        probability = float(forecast["risk_neutral_probability_up"])

        if not observed <= created < deadline:
            raise ValueError(f"Invalid forecast timing in {path.name}")

        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"Invalid probability in {path.name}")

        slug = forecast["contract_id"]

        if (
            slug not in selected
            or created < selected[slug]["created"]
        ):
            selected[slug] = {
                "created": created,
                "forecast": forecast,
                "filename": path.name,
            }

    results = []
    scores = []

    for slug, entry in selected.items():
        forecast = entry["forecast"]
        deadline = parse_time(forecast["deadline_utc"])
        probability = float(forecast["risk_neutral_probability_up"])

        record = {
            "contract_id": slug,
            "forecast_file": entry["filename"],
            "probability_up": probability,
            "minutes_before_deadline": (
                deadline - entry["created"]
            ).total_seconds() / 60,
            "checked_utc": datetime.now(timezone.utc).isoformat(),
        }

        if datetime.now(timezone.utc) < deadline:
            record["status"] = "WAITING_FOR_DEADLINE"
            results.append(record)
            print(slug, "— waiting for the contract deadline")
            continue

        url = (
            "https://gateway.polymarket.us/v1/markets/"
            + quote(slug, safe="")
            + "/settlement"
        )

        request = Request(
            url,
            headers={"User-Agent": "StudentMarketResearch/1.0"},
        )

        try:
            with urlopen(request, timeout=15) as response:
                settlement = json.load(response)

            if settlement.get("slug") != slug:
                raise ValueError("Settlement contract does not match.")

            payout = settlement.get("settlement")
            record["settlement_response"] = settlement

            # Do not turn missing data into a losing outcome.
            if (
                isinstance(payout, bool)
                or not isinstance(payout, (int, float))
                or payout not in (0, 1)
            ):
                record["status"] = "REVIEW_NONBINARY_OR_MISSING_SETTLEMENT"
                print(slug, "— no standard binary settlement to score")
            else:
                outcome = int(payout)
                score = (probability - outcome) ** 2

                record.update({
                    "status": "SCORED",
                    "outcome_up": outcome,
                    "brier_score": score,
                    "coin_flip_brier_score": 0.25,
                })
                scores.append(score)

                print("\nContract:", slug)
                print("Outcome:", "UP" if outcome else "DOWN")
                print(f"Saved probability of Up: {probability:.2%}")
                print(f"Brier score: {score:.4f}")
                print("50/50 baseline score: 0.2500")

        except HTTPError as error:
            if error.code == 404:
                record["status"] = "SETTLEMENT_NOT_AVAILABLE"
                print(slug, "— settlement not available; check again later")
            else:
                record["status"] = "ERROR"
                record["error"] = f"HTTP {error.code}"
                print(slug, "—", record["error"])

        except Exception as error:
            record["status"] = "ERROR"
            record["error"] = f"{type(error).__name__}: {error}"
            print(slug, "—", record["error"])

        results.append(record)

    folder = ROOT / "data" / "evaluations"
    folder.mkdir(parents=True, exist_ok=True)

    filename = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    ) + ".json"

    (folder / filename).write_text(
        json.dumps(results, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nUnique contracts scored: {len(scores)}")

    if scores:
        print(f"Average Brier score: {sum(scores) / len(scores):.4f}")

    print("Saved:", folder / filename)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Stopped: {type(error).__name__}: {error}")