"""How many shares fit an account, an entry and a stop, and what a price gap would cost.

Example prompt: "How many shares can I buy with 5,000 dollars, entry 100, stop 96, 1% risk?"

It is arithmetic on numbers the owner typed. It tests nothing, so it writes no ledger row and adds
no try. It sets no limit on the risk and gives no advice: it says what the numbers mean, and it
shows losses beyond the stop because a stop alone reads like a maximum loss. A wrong input gives a
sentence and not an error, because the owner reads the answer in a chat.
"""

from __future__ import annotations

import math

import numpy as np

from alpha_terminal.engine.clean import contract_note
from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.setup_lab.load import (
    SetupLabError,
    line_of,
    load_bars,
    written,
)
from alpha_terminal.sizing.fees import order_fee
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import Reading as PositionSize

GAPS_PCT = (5, 10, 20)
# 10,000 at 1% with entry 1.1 and stop 1.0 is 999.9999999999991 shares in floating point.
ROUNDING = 1e-9
SAME_CURRENCY = "The account and the prices are taken to be in the same currency."
PENCE = "London prices are in pence, so give the account in pence too."
NOT_A_MAXIMUM = (
    "The stop sets the planned loss. It is not a maximum loss, because a price can open beyond "
    "a stop. It is also not a volatility target."
)


def _number(value: object) -> float:
    """The value as a number; NaN when it is not a finite one."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _why_no_size(above_zero: dict[str, float], fees: dict[str, float]) -> str:
    """The first input that gives no size, as a sentence; empty when all are usable."""
    for name, value in {**above_zero, **fees}.items():
        if math.isnan(value):
            return f"The {name} is not a number, so there is no size."
    for name, value in above_zero.items():
        if value <= 0:
            return f"The {name} must be above 0, so there is no size."
    for name, value in fees.items():
        if value < 0:
            return f"The {name} must be 0 or more, so there is no size."
    if above_zero["stop"] == above_zero["entry"]:
        return "The stop is equal to the entry, so there is no size."
    return ""


def _six_digits(value: float) -> str:
    return np.format_float_positional(value, precision=6, fractional=False, trim="-")


def _price(value: float) -> str:
    """At least two decimals, and more where six digits hold them (a currency pair)."""
    text = _six_digits(value)
    return text if len(text.partition(".")[2]) > 2 else f"{value:,.2f}"


def _count(shares: float, whole: bool) -> str:
    return (
        f"{shares:,} {'share' if shares == 1 else 'shares'}"
        if whole
        else (f"{_six_digits(shares)} shares")
    )


def _round_down(shares: float, whole: bool) -> float:
    return math.floor(shares + ROUNDING) if whole else shares


def _figures(account: float, entry: float, stop: float, shares: float, whole: bool) -> dict:
    """The size and its losses before fees, in money and in percent of the account."""
    distance = abs(entry - stop)
    away = 1 if stop > entry else -1  # the direction in which the trade loses
    gaps = []
    for pct in GAPS_PCT:
        opening = stop * (1 + away * pct / 100)
        loss = shares * abs(entry - opening)
        gaps.append({"pct": pct, "open": opening, "loss": loss, "loss_pct": loss / account * 100})
    loss, value = shares * distance, shares * entry
    data = {
        "shares": shares,
        "side": "short" if away > 0 else "long",
        "loss_at_stop": loss,
        "loss_at_stop_pct": loss / account * 100,
        "value": value,
        "times_account": value / account,
        "gaps": gaps,
        "without_borrowing": None,
    }
    if value > account * (1 + ROUNDING):
        most = _round_down(account / entry, whole)
        data["without_borrowing"] = {"shares": most, "loss_at_stop": most * distance}
    return data


def _size_lines(data: dict, whole: bool) -> list[str]:
    lines = [
        f"{_count(data['shares'], whole)}, {data['side']}.",
        f"Loss at the stop: {data['loss_at_stop']:,.2f} "
        f"({data['loss_at_stop_pct']:.2f}% of the account).",
        f"Total value: {data['value']:,.2f} ({data['times_account']:,.2f} times your money).",
    ]
    if most := data["without_borrowing"]:
        lines.append(
            f"This needs {round(data['times_account'], 2)} times your money. Without borrowed "
            f"money the most is {_count(most['shares'], whole)} before fees, which risks "
            f"{most['loss_at_stop']:,.2f}."
        )
    return lines


def _fee_lines(data: dict, pct: float, per_share: float | None, minimum: float, sent: bool) -> list:
    """What both orders cost, and which fee that is."""
    first, last = ("buy", "sell") if data["side"] == "long" else ("sell", "buy back")
    if per_share is None:
        used = f"Fee used: {_price(pct)}% of the value of each order"
    else:
        used = f"Fee used: {_price(per_share)} a share"
    if minimum:
        used += f", at least {_price(minimum)} an order"
    if sent:
        used += ", as you gave it."
    else:
        used += ". It is an example until you give your broker's own fee table."
    if data["fee_entry"] + data["fee_stop"] == 0:
        used += " No fee is counted, so the losses are not after costs."
    return [
        f"Fees: {data['fee_entry']:,.2f} to {first} and {data['fee_stop']:,.2f} to {last} at the "
        f"stop. Loss at the stop with fees: {data['loss_with_fees']:,.2f}.",
        used,
    ]


def _worst_day(
    symbol: str, side: str, value: float, my_data: bool
) -> tuple[dict | None, list[str]]:
    """The market's largest one-day move against the trade, and its cost on this position."""
    try:
        call = f"position_size(..., symbol={written(symbol)}, my_data=True)"
        bars = load_bars(symbol, my_data=my_data, call=call)
    except (TerminalApiError, SetupLabError) as error:
        return None, [
            f"The past of {symbol} was not read, because its daily bars could not be loaded. "
            f"{error}"
        ]
    days = np.datetime_as_string(bars["ts"].to_numpy().astype("datetime64[s]"), unit="D")
    # Rounded, so that two equal moves stay equal and the earlier one keeps its place.
    against = (bars["close"].pct_change() * (-1 if side == "long" else 1)).round(12)
    word = "fall" if side == "long" else "rise"
    past = {"first_day": str(days[0]), "last_day": str(days[-1]), "date": None}
    said = f"The daily bars of {symbol} hold no one-day {word}."
    if against.max() > 0:
        at = int(against.idxmax())
        move = float(against[at])
        past |= {"date": str(days[at]), "move_pct": move * 100, "loss": value * move}
        said = (
            f"Worst one-day {word} of {symbol}, close to close: {move * 100:.2f}% on {days[at]}. "
            f"On this position that costs {value * move:,.2f}."
        )
    return past, [
        said,
        f"Read: daily bars from {days[0]} to {days[-1]}, UTC days with extended hours. "
        "A worse day can come.",
        *filter(None, [line_of([symbol], my_data), contract_note(symbol, bars)]),
    ]


def position_size(
    account: float,
    *,
    entry: float,
    stop: float,
    risk_pct: float = 1.0,
    commission_pct: float | None = None,
    fee_per_share: float | None = None,
    min_fee: float = 0.0,
    whole: bool = True,
    symbol: str | None = None,
    my_data: bool = False,
) -> PositionSize:
    """The shares that lose `risk_pct` of `account` at the stop; a stop above the entry is a short.

    `symbol` adds the market's worst day, with `my_data=True` from the owner's file of that name in
    My Data. A pair (`BTC/USD`) is never rounded to whole units.
    """
    account, entry, stop, risk_pct = map(_number, (account, entry, stop, risk_pct))
    pct = DEFAULT_COMMISSION_PCT if commission_pct is None else _number(commission_pct)
    per_share = None if fee_per_share is None else _number(fee_per_share)
    minimum = _number(min_fee)
    problem = _why_no_size(
        {"account": account, "entry": entry, "stop": stop, "risk in percent": risk_pct},
        {"commission": pct, "fee a share": per_share or 0.0, "smallest fee": minimum},
    )
    if problem:
        return PositionSize(problem, {"shares": None})
    name = symbol or ""
    whole = whole and "/" not in name
    at_risk, distance = account * risk_pct / 100, abs(entry - stop)
    shares = _round_down(at_risk / distance, whole)
    if shares == 0:
        return PositionSize(
            f"One share risks {_price(distance)}, more than the {_price(at_risk)} you want to "
            "risk, so the answer is 0 shares.",
            {"shares": 0},
        )
    data = _figures(account, entry, stop, shares, whole)
    fee = {"pct": pct, "per_share": per_share, "minimum": minimum}
    data["fee_entry"] = order_fee(shares, entry, **fee)
    data["fee_stop"] = order_fee(shares, stop, **fee)
    data["loss_with_fees"] = data["loss_at_stop"] + data["fee_entry"] + data["fee_stop"]
    lines = _size_lines(data, whole)
    sent = commission_pct is not None or per_share is not None
    lines += _fee_lines(data, pct, per_share, minimum, sent)
    lines += [
        f"If the price opens {gap['pct']}% beyond the stop ({_price(gap['open'])}): loss "
        f"{gap['loss']:,.2f} ({gap['loss_pct']:.2f}% of the account) before fees."
        for gap in data["gaps"]
    ]
    if name:
        data["past"], past_lines = _worst_day(name, data["side"], data["value"], my_data)
        lines += past_lines
    lines.append(SAME_CURRENCY)
    if name.upper().endswith(".UK"):
        lines.append(PENCE)
    lines.append(NOT_A_MAXIMUM)
    return PositionSize("\n".join(lines), data)
