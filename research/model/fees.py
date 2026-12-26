from decimal import Decimal, ROUND_HALF_EVEN

# Standard taker fee schedule effective October 19, 2026.
TAKER_COEFFICIENT = Decimal("0.0695")
CENT = Decimal("0.01")


def standard_taker_fee(price, quantity):
    """Estimate the fee for one fill, before any rebates."""
    price = Decimal(str(price))
    quantity = Decimal(str(quantity))

    if not price.is_finite() or not quantity.is_finite():
        raise ValueError("Price and quantity must be finite numbers.")

    if not Decimal("0.01") <= price <= Decimal("0.99"):
        raise ValueError("Price must be between $0.01 and $0.99.")

    # This initial paper-trading calculator uses whole shares.
    if quantity <= 0 or quantity != quantity.to_integral_value():
        raise ValueError("Quantity must be a positive whole number.")

    exact_fee = (
        TAKER_COEFFICIENT
        * quantity
        * price
        * (Decimal("1") - price)
    )

    return exact_fee.quantize(CENT, rounding=ROUND_HALF_EVEN)


def main():
    # Example only: 10 shares purchased at $0.40 each.
    price = Decimal("0.40")
    quantity = 10

    purchase_cost = price * quantity
    fee = standard_taker_fee(price, quantity)
    total_cost = purchase_cost + fee
    cost_per_share = total_cost / quantity

    print("FEE EXAMPLE — no orders placed")
    print(f"Shares: {quantity}")
    print(f"Price per share: ${price:.2f}")
    print(f"Purchase cost: ${purchase_cost:.2f}")
    print(f"Estimated taker fee: ${fee:.2f}")
    print(f"Total cost: ${total_cost:.2f}")
    print(f"Cost per share including fee: ${cost_per_share:.4f}")
    print("Assumes one fill, no rebates, and no slippage.")


if __name__ == "__main__":
    main()