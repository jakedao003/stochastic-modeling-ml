# The markets the research model will study.
ASSETS = {
    "Bitcoin": "crypto:btc",
    "Gold": "commodity:gold",
    "Silver": "commodity:silver",
}

# Request this much historical data.
HISTORY_DAYS = 90

# Use this many past hourly returns for each prediction.
LOOKBACK_HOURS = 48


if __name__ == "__main__":
    print("Research model configuration")
    print("----------------------------")

    for name, identifier in ASSETS.items():
        print(f"{name}: {identifier}")

    print(f"\nRequested history: {HISTORY_DAYS} days")
    print(f"Model lookback: {LOOKBACK_HOURS} hourly returns")