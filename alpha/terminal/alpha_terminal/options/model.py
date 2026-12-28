"""The Black-Scholes-Merton price of a European option, for a second look at a quoted one.

Carried from Project-ALPHA (`alpha_data.options.pricing`), cut to the price. Sources: Black and
Scholes 1973 (Journal of Political Economy 81); Merton 1973 (Bell Journal of Economics 4) for the
dividend yield. US stock options can be exercised early, so for a put, or a call before a dividend,
the model's price is a little low. It is used here for differences between two moments of the same
contract, not to say what a contract is worth.
"""

from __future__ import annotations

import math

YEAR = 365.0


def _normal(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def price(
    kind: str, spot: float, strike: float, days: float, iv: float, rate: float, dividends: float = 0
) -> float:
    """`iv`, `rate` and `dividends` are yearly fractions; `days` are calendar days to expiry."""
    if kind not in ("call", "put") or not (spot > 0 and strike > 0 and iv > 0):
        raise ValueError("the option needs a kind, a price, a strike and a volatility above 0")
    sign = 1.0 if kind == "call" else -1.0
    if days <= 0:
        return max(sign * (spot - strike), 0.0)
    years = days / YEAR
    forward = spot * math.exp((rate - dividends) * years)
    spread = iv * math.sqrt(years)
    d1 = math.log(forward / strike) / spread + spread / 2
    value = forward * _normal(sign * d1) - strike * _normal(sign * (d1 - spread))
    return math.exp(-rate * years) * sign * value


def lost_to_time(
    kind: str, spot: float, strike: float, days: float, iv: float, rate: float, span: float = 7
) -> float:
    """What the option's price falls in `span` days when nothing else changes."""
    later = price(kind, spot, strike, days - span, iv, rate)
    return price(kind, spot, strike, days, iv, rate) - later


def at_expiry(kind: str, strike: float, paid: float, spot: float) -> float:
    """The result of one bought option, per share, at expiry."""
    return max((spot - strike) if kind == "call" else (strike - spot), 0.0) - paid
