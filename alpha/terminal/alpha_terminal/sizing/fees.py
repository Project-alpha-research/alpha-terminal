"""The fee of one order, as retail brokers charge it: by value or by share, with a smallest fee.

It stands apart from `engine.costs` because a test pays one flat percentage, while a real order of a
small account often pays the smallest fee, which a percentage hides.
"""

from __future__ import annotations


def order_fee(
    shares: float,
    price: float,
    *,
    pct: float,
    per_share: float | None = None,
    minimum: float = 0.0,
) -> float:
    """The fee in money; `per_share`, when it is given, replaces the percentage of the value."""
    if shares == 0:
        return 0.0
    fee = shares * price * pct / 100 if per_share is None else shares * per_share
    return max(minimum, fee)
