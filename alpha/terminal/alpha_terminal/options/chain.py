"""One market's option chain, cleaned: which rows have a price that can be used, and why not.

Why it is built this way: LSE's chain gives the last traded price, not a bid and an ask, and each
row carries the stock price of its own last update, which may be weeks old. So the stock price
is taken from the newest row, and a row whose last trade is older than `STALE_DAYS`, or whose price
lies below what exercise would pay or above all that the option can be worth, gets a reason and no
number. If LSE sends a bid and an ask one day, a crossed quote or one without a bid gets a reason
too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

STALE_DAYS = 3  # a late Friday trade is still usable for most of Monday
COLUMNS = ["kind", "strike", "expiry", "price", "iv", "traded", "volume", "why_not"]


class OptionsError(ValueError):
    """There is no usable answer; the message is one plain sentence."""


@dataclass(frozen=True)
class Chain:
    symbol: str
    spot: float
    spot_at: pd.Timestamp
    table: pd.DataFrame  # COLUMNS, one row per contract; `why_not` is empty for a usable row


def _number(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _time(row: dict, *names: str) -> pd.Timestamp:
    for name in names:
        at = pd.to_datetime(row.get(name), utc=True, errors="coerce")
        if at is not None and not pd.isna(at):
            return at
    return pd.NaT


def beyond_limit(kind: str, strike: float, spot: float, paid: float) -> str:
    """The limit that `paid` breaks beside this stock price: "low", "high", or "" for none.

    The low limit is what exercise pays, less 2% for a stock price of a moment before. The high one
    is the whole stock for a call and the whole strike for a put.
    """
    if paid < (spot - strike if kind == "call" else strike - spot) * 0.98:
        return "low"
    return "high" if paid >= (spot if kind == "call" else strike) else ""


def why_not(row: dict, kind: str, strike: float, spot: float, now: pd.Timestamp) -> str:
    """The reason a row's price cannot be used, or an empty text."""
    paid, traded = _number(row.get("last_price")), _time(row, "last_trade_at")
    bid, ask = _number(row.get("bid")), _number(row.get("ask"))
    if bid > ask:
        return "its quote is crossed: the bid lies above the ask"
    if not (math.isnan(bid) and math.isnan(ask)) and not bid > 0:
        return "nobody bids for it now, so it cannot be sold at this price"
    if not paid > 0:
        return "it has no traded price"
    if pd.isna(traded):
        return "the time of its last trade is not known"
    if now - traded > pd.Timedelta(days=STALE_DAYS):
        return f"its last trade was on {traded:%Y-%m-%d}, more than {STALE_DAYS} days ago"
    limit = beyond_limit(kind, strike, spot, paid)
    if limit == "low":
        return (
            "its last price lies below what exercise would pay, so it is older than the stock price"
        )
    if limit and kind == "call":
        return "its last price is more than the whole stock, so it is older than the stock price"
    if limit:
        return "its last price is as much as its strike or more, so it cannot be right"
    return ""


def read_chain(symbol: str, rows: list[dict], now: datetime) -> Chain:
    """The chain of `/api/options/chain` with one stock price for all of it."""
    now = pd.Timestamp(now)
    dated = [
        (at, spot)
        for row in rows
        if (spot := _number(row.get("underlying_price"))) > 0
        and not pd.isna(at := _time(row, "updated_at", "last_trade_at"))
    ]
    if not dated:
        raise OptionsError(f"LSE has no option prices for {symbol}.")
    spot_at, spot = max(dated)
    kept = []
    for row in rows:
        kind, strike = str(row.get("contract_type")).lower(), _number(row.get("strike"))
        expiry = str(row.get("expiry"))[:10]
        if kind not in ("call", "put") or not strike > 0 or expiry < f"{now:%Y-%m-%d}":
            continue
        iv = _number(row.get("iv"))
        kept.append(
            {
                "kind": kind,
                "strike": strike,
                "expiry": expiry,
                "price": _number(row.get("last_price")),
                "iv": iv if 0 < iv < 4 else math.nan,
                "traded": _time(row, "last_trade_at"),
                "volume": _number(row.get("volume_today")),
                "why_not": why_not(row, kind, strike, spot, now),
            }
        )
    table = pd.DataFrame(kept, columns=COLUMNS)
    return Chain(
        symbol, spot, spot_at, table.sort_values(["expiry", "strike", "kind"], ignore_index=True)
    )


def straddle(chain: Chain, expiry: str) -> tuple[float, float]:
    """(strike, price of call plus put) at the strike nearest to the stock with both usable."""
    usable = chain.table[chain.table["expiry"].eq(expiry) & chain.table["why_not"].eq("")]
    both = usable.pivot_table(index="strike", columns="kind", values="price", aggfunc="last")
    both = both.reindex(columns=["call", "put"]).dropna()
    if both.empty:
        raise OptionsError(f"No strike of {expiry} has a usable price for both a call and a put.")
    strike = min(both.index, key=lambda k: (abs(k - chain.spot), k))
    return float(strike), float(both.loc[strike].sum())
