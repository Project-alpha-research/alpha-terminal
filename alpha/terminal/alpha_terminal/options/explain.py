"""One bought option in plain words: what it costs, what must happen, and what time takes.

Example prompt: "Explain the NVDA 180 call for January in plain words."

    from alpha_terminal.options.explain import explain_option
    print(explain_option("NVDA", 180, "2027-01-15"))
    print(explain_option("NVDA", 170, "2027-01-15", kind="put", price=4.10))

Why it is built this way: every figure rests on the price that is paid, and LSE gives the last trade
and no quote. So a price that is too old, or that cannot be right, gives its reason and no number,
and the owner can give his broker's price instead. The week's cost is the difference of two model
prices of the same option. The text gives no chance and no advice. Nothing is tested: no ledger row
and no try.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

from alpha_terminal.options.chain import Chain, OptionsError, beyond_limit
from alpha_terminal.options.model import at_expiry, lost_to_time
from alpha_terminal.options.source import SHARES, load_chain, nearest, read_expiry, report_before
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading

WEEK = 7
MOVES = (-20, -10, 0, 10, 20)  # percent of the stock price
LAST_TRADE = "This is the last trade, not a quote. The price you pay can differ."
SELLER = (
    "US stock options can be exercised on any day. That concerns the seller: a seller can be "
    "assigned early, most often a call the day before a dividend."
)
MULTIPLIER = "One contract is 100 shares; after a split or a merger some contracts differ."


def _above_zero(value: object, sentence: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = math.nan
    if isinstance(value, bool) or not (math.isfinite(number) and number > 0):
        raise OptionsError(sentence)
    return number


def _finite_rate(rate: object) -> float:
    try:
        number = float(rate)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise OptionsError("rate= must be a number, for example 0.04 for 4%.")
    return number


def _row(chain: Chain, kind: str, strike: float, expiry: str) -> dict:
    table = chain.table[chain.table["kind"].eq(kind) & chain.table["expiry"].eq(expiry)]
    found = table[(table["strike"] - strike).abs() < 1e-6]
    if len(found):
        return found.iloc[-1].to_dict()
    near = nearest(table["strike"].unique().tolist(), lambda k: abs(k - strike))
    text = f"There is no {chain.symbol} {strike:g} {kind} of {expiry}."
    if near:
        text += f" The nearest strikes: {', '.join(f'{k:g}' for k in near)}."
    raise OptionsError(text)


def _not_right(kind: str, strike: float, spot: float, paid: float) -> str:
    """Why the owner's own price cannot be right beside this stock price; empty when it can."""
    limit = beyond_limit(kind, strike, spot, paid)
    if limit == "low":
        inside = spot - strike if kind == "call" else strike - spot
        return (
            f"the price you gave lies below the {inside:,.2f} that exercise would pay now, so it "
            "is not of the same moment as the stock price"
        )
    if limit and kind == "call":
        return "a call is never worth the whole stock"
    return "a put is never worth its whole strike" if limit else ""


def _price_line(row: dict, paid: float, contracts: int, given: bool) -> str:
    shares = contracts * SHARES
    count = "1 contract" if contracts == 1 else f"{contracts:,} contracts"
    line = f"Price: {paid:,.2f} a share"
    total = f"{paid * shares:,.2f} for {count} of {SHARES} shares"
    if given:
        return f"{line} as you gave it, {total}."
    sold = "" if math.isnan(row["volume"]) else f", {row['volume']:,.0f} that day"
    return f"{line}, {total}; traded {row['traded']:%Y-%m-%d %H:%M} UTC{sold}. {LAST_TRADE}"


def _week_line(row: dict, spot: float, days: int, paid: float, shares: int, rate: float) -> tuple:
    """(what 7 days take from one share's price, the sentence)."""
    if days == 0:
        return None, "It expires today, so no time value is left to lose after today."
    if math.isnan(row["iv"]):
        return None, "The week's cost is unknown: LSE gives no volatility for this option."
    if row["why_not"]:
        return (
            None,
            f"The week's cost is unknown: LSE's volatility is not usable, {row['why_not']}.",
        )
    lost = lost_to_time(row["kind"], spot, row["strike"], days, row["iv"], rate, WEEK)
    model = (
        f" (Black, Scholes and Merton, a volatility of {row['iv']:.0%} and "
        f"a rate of {100 * rate:g}%)"
    )
    size = f"{abs(lost):,.2f} a share, {abs(lost) * shares:,.2f} in all: {abs(lost) / paid:.0%} "
    size += f"of the price{model}"
    if days < WEEK:
        unit = "day" if days == 1 else "days"
        return lost, f"In its last {days} {unit} all of its time value goes: {size}."
    verb = "costs" if lost >= 0 else "adds"
    return lost, f"When the stock and its volatility stay as they are, a week {verb} {size}."


def _expiry_table(kind: str, strike: float, paid: float, spot: float, shares: int) -> list[dict]:
    return [
        {
            "move_pct": move,
            "stock": (stock := spot * (1 + move / 100)),
            "a_share": (result := at_expiry(kind, strike, paid, stock)),
            "in_all": result * shares,
        }
        for move in MOVES
    ]


def _expiry_lines(rows: list[dict]) -> list[str]:
    lines = ["The result at expiry, by the stock price on that day:"]
    for row in rows:
        move = row["move_pct"]
        word = "unchanged" if move == 0 else f"{abs(move)}% {'up' if move > 0 else 'down'}"
        lines.append(
            f"{row['stock']:,.2f} ({word}): {row['a_share']:+,.2f} a share, {row['in_all']:+,.2f}"
        )
    return lines


def _exercise_line(kind: str, strike: float, shares: int) -> str:
    money, count = f"{strike * shares:,.2f}", f"{shares:,} shares"
    happens = (
        f"a call then buys {count} for {money}, a put sells {count}"
        if kind == "call"
        else f"a put then sells {count} for {money}, a call buys {count}"
    )
    return (
        f"An option that is worth 0.01 or more at expiry is exercised by itself: {happens}. "
        "Sell it before if you do not want that."
    )


def _explained(
    chain: Chain, row: dict, days: int, paid: float, contracts: int, rate: float, given: bool
) -> Reading:
    kind, strike, expiry, spot = row["kind"], row["strike"], row["expiry"], chain.spot
    shares = contracts * SHARES
    even = strike + paid if kind == "call" else strike - paid
    needed = 100 * (even / spot - 1)
    week, week_line = _week_line(row, spot, days, paid, shares, rate)
    table = _expiry_table(kind, strike, paid, spot, shares)
    away = "expires today" if days == 0 else f"{days} {'day' if days == 1 else 'days'} away"
    span = "today" if days == 0 else f"in {days} {'day' if days == 1 else 'days'}"
    lines = [
        f"{chain.symbol} {strike:g} {kind} of {expiry}, {away}.",
        _price_line(row, paid, contracts, given),
        f"Break-even at expiry: {even:,.2f}. The stock is at {spot:,.2f}, so the move needed is "
        f"{needed:+.2f}% {span}. That stock price is of {chain.spot_at:%Y-%m-%d %H:%M} UTC.",
        f"The most that can be lost is {paid * shares:,.2f}, all that was paid. "
        "No chance is given here.",
        week_line,
        *_expiry_lines(table),
        "Your broker's fees are not in these numbers.",
        _exercise_line(kind, strike, shares),
        SELLER,
        MULTIPLIER,
    ]
    if report := report_before(chain.symbol, expiry):
        lines.append(report)
    data = {
        "stock": spot,
        "paid": paid,
        "days": days,
        "break_even": even,
        "needed_pct": needed,
        "most_lost": paid * shares,
        "week_a_share": week,
        "at_expiry": table,
    }
    return Reading("\n".join(lines), data)


def explain_option(
    symbol: str,
    strike: float,
    expiry: str,
    kind: str = "call",
    price: float | None = None,
    contracts: int = 1,
    rate: float = 0.04,
    *,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> Reading:
    """One bought option: cost, break-even, the move it needs, the week's cost, results at expiry.

    `expiry` is a day such as "2027-01-15" and `kind` is "call" or "put". `price` is your broker's
    price a share; without it the last trade is used. `rate` is the yearly interest of the model.
    """
    symbol, kind, now = symbol.strip().upper(), str(kind).lower(), now or datetime.now(UTC)
    try:
        if kind not in ("call", "put"):
            raise OptionsError('kind= is "call" or "put".')
        strike = _above_zero(strike, "The strike must be a number above 0.")
        if isinstance(contracts, bool) or not isinstance(contracts, int) or contracts < 1:
            raise OptionsError("contracts= must be a whole number above 0.")
        paid = None
        if price is not None:
            paid = _above_zero(price, "price= must be a number above 0.")
        rate, (expiry, days) = _finite_rate(rate), read_expiry(expiry, now)
        chain = load_chain(symbol, api or TerminalApi(), now, expiry)
        row = _row(chain, kind, strike, expiry)
        named = f"No number: {symbol} {strike:g} {kind} of {expiry}: "
        if paid is None and row["why_not"]:
            raise OptionsError(f"{named}{row['why_not']}. Give price= from your broker.")
        if paid is not None and (wrong := _not_right(kind, strike, chain.spot, paid)):
            raise OptionsError(f"{named}{wrong}.")
    except (OptionsError, TerminalApiError) as error:
        return Reading(str(error), {})
    given = paid is not None
    return _explained(chain, row, days, paid if given else row["price"], contracts, rate, given)
