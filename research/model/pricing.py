import math
from statistics import NormalDist

from volatility import calculate_volatility


def digital_above(
    spot,
    strike,
    hours,
    sigma_hourly,
    rate_hourly=0.0,
    carry_hourly=0.0,
):
    """
    Model a $1 payout if the final price exceeds the strike.

    All time-related inputs use hours.
    carry_hourly is the assumed risk-neutral price drift.
    Zero interest and zero carry are demonstration assumptions.
    """
    values = (
        spot, strike, hours, sigma_hourly,
        rate_hourly, carry_hourly,
    )

    if not all(math.isfinite(value) for value in values):
        raise ValueError("All inputs must be finite numbers.")

    if min(spot, strike, hours, sigma_hourly) <= 0:
        raise ValueError(
            "Prices, time remaining, and volatility must be positive."
        )

    variance = sigma_hourly ** 2 * hours

    d2 = (
        math.log(spot)
        - math.log(strike)
        + carry_hourly * hours
        - 0.5 * variance
    ) / math.sqrt(variance)

    probability = NormalDist().cdf(d2)
    present_value = math.exp(-rate_hourly * hours) * probability

    return probability, present_value


if __name__ == "__main__":
    volatility = calculate_volatility()

    # Hypothetical example, NOT current market prices.
    SPOT = 4000.00
    STRIKE = 3990.00
    HOURS = 1.0

    probability, value = digital_above(
        spot=SPOT,
        strike=STRIKE,
        hours=HOURS,
        sigma_hourly=volatility["hourly_volatility"],
    )

    print("DEMO: hypothetical prices; zero interest and carry")
    print(f"Assumed gold price: ${SPOT:,.2f}")
    print(f"Threshold: ${STRIKE:,.2f}")
    print(f"Time remaining: {HOURS} hour")
    print(f"Volatility data through: {volatility['as_of_utc']}")
    print(f"Risk-neutral probability: {probability:.2%}")
    print(f"Model value per $1 payout: ${value:.4f}")