"""What a monthly deposit in one name would have become, beside cash and after inflation.

Why it is built this way: money paid in month by month has no single start, so its return is the
one yearly rate that turns every payment, each from its own day, into the last value (the
money-weighted return). Each figure uses only bars up to the last day asked for, and consumer
prices and the Fed funds rate count only from the moment they were published. It tests no trading
idea, so its ledger row counts no try.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from alpha_terminal.context import known_on
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.grow_text import text_of
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long
from alpha_terminal.research.reading import ResearchError, bars_facts, look_key, record
from alpha_terminal.text import Reading, day

DAY = 86_400
YEAR_DAYS = 365.25
RATE, PRICES = "DFF", "CPIAUCSL"
LATER_STARTS = (5, 10)  # years after the first start


def _stamp(name: str, value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).timestamp()
    except (TypeError, ValueError):
        raise ResearchError(f"{name} is {value!r}, not a day such as 2000-01-31.") from None


def _amount(name: str, value: float) -> float:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        amount = np.nan
    if not np.isfinite(amount) or amount < 0:
        raise ResearchError(f"{name} is {value!r}, not an amount of 0 or more dollars.")
    return amount


def _bars(symbol: str, start: str | None, end: str | None) -> pd.DataFrame:
    """The bars from `start` to `end`, cut before anything is worked out from them."""
    bars = load_long(symbol)
    first, last = _stamp("start", start), _stamp("end", end)
    keep = np.ones(len(bars), dtype=bool)
    if first is not None:
        keep &= bars["ts"].to_numpy() >= first
    if last is not None:
        keep &= bars["ts"].to_numpy() <= last
    if not keep.any():
        ts = bars["ts"]
        raise ResearchError(
            f"No bars between these days. The files of {symbol} go from {day(ts.iloc[0])} "
            f"to {day(ts.iloc[-1])}."
        )
    return bars[keep].reset_index(drop=True)


def _known(bars: pd.DataFrame, name: str) -> tuple[np.ndarray | None, str]:
    """The value of an outside series known at each bar's close, or the reason why there is none."""
    try:
        return known_on(bars, [name])[name].to_numpy("float64"), ""
    except LocalDataError as error:
        return None, str(error)


def _payments(ts: np.ndarray, start_with: float, monthly: float) -> np.ndarray:
    """Dollars paid in on each bar: the first bar, then the first bar of each later month."""
    months = pd.to_datetime(ts, unit="s").to_period("M").to_numpy()
    paid = np.where(np.r_[True, months[1:] != months[:-1]], monthly, 0.0)
    paid[0] += start_with
    return paid


def _yearly_rate(ts: np.ndarray, paid: np.ndarray, value: float) -> float | None:
    """The rate a year, in percent, at which the payments become `value`; None when none exists."""
    at = np.flatnonzero(paid)
    years = (ts[-1] - ts[at]) / DAY / YEAR_DAYS
    amounts = paid[at]

    def short(rate: float) -> float:
        return float(np.sum(amounts * (1.0 + rate) ** years) - value)

    low, high = -0.99, 10.0
    if not years.any() or short(low) * short(high) > 0:
        return None
    return float(brentq(short, low, high, xtol=1e-12)) * 100.0


def _invested(bars: pd.DataFrame, paid: np.ndarray, side_rate: float, dividends: bool) -> dict:
    """Every payment and every dividend buys at the open of its bar, parts of a share allowed."""
    open_ = bars["open"].to_numpy("float64")
    each = bars["dividend"].to_numpy("float64") if dividends else np.zeros(len(bars))
    shares = received = commission = 0.0
    for bar in np.flatnonzero((paid > 0) | (each > 0)):
        income = shares * each[bar]  # only the shares held before this bar get it
        received += income
        cash = paid[bar] + income
        spent = cash / (1.0 + side_rate)
        commission += cash - spent
        shares += spent / open_[bar]
    value = shares * float(bars["close"].iloc[-1])
    ts = bars["ts"].to_numpy("float64")
    return {
        "value": value,
        "dividends": received,
        "commission": commission,
        "per_year_pct": _yearly_rate(ts, paid, value),
        "worst_fall_pct": _worst_fall(bars, each),
    }


def _worst_fall(bars: pd.DataFrame, each: np.ndarray) -> float:
    """The worst fall of one share with its dividends, so that no payment hides it."""
    close = bars["close"].to_numpy("float64")
    path = np.cumprod(np.r_[1.0, (close[1:] + each[1:]) / close[:-1]])
    return float((1.0 - path / np.maximum.accumulate(path)).max()) * 100.0


def _in_cash(ts: np.ndarray, paid: np.ndarray, rate: np.ndarray) -> dict:
    """The same payments at the Fed funds rate known at the bar before, for days / 360."""
    earned = np.nan_to_num(rate[:-1]) / 100.0 * np.diff(ts) / DAY / 360.0
    growth = np.cumprod(np.r_[1.0, 1.0 + earned])
    value = float(np.sum(paid / growth) * growth[-1])
    return {"value": value, "per_year_pct": _yearly_rate(ts, paid, value)}


def _unknown_rates(rate: np.ndarray | None) -> list[str]:
    """The last bar's rate would only be earned after the end, so it is not counted."""
    earned = np.zeros(0) if rate is None else rate[:-1]
    known = int(np.isfinite(earned).sum())
    if known == len(earned):
        return []
    return [
        f"The Fed funds rate is known on {known} of {len(earned)} bars; cash earns nothing on the "
        "others."
    ]


def _after_inflation(
    ts: np.ndarray, paid: np.ndarray, index: np.ndarray, value: float
) -> tuple[dict | None, str]:
    """The payments in the dollars of the last bar, or the day from which that can be worked out."""
    unknown = np.flatnonzero(~np.isfinite(index[paid > 0]))
    if not np.isfinite(index[-1]):
        return None, "consumer prices are not known on the last day."
    if len(unknown):
        after = np.flatnonzero(~np.isfinite(index))[-1] + 1
        return (
            None,
            f"consumer prices are not known on each payment; it works from {day(ts[after])}.",
        )
    today = paid.copy()
    today[paid > 0] *= index[-1] / index[paid > 0]
    return {
        "paid_in": float(today.sum()),
        "value": value,
        "per_year_pct": _yearly_rate(ts, today, value),
    }, ""


def _reading(
    bars: pd.DataFrame,
    outside: Mapping[str, np.ndarray | None],
    amounts: tuple[float, float],
    side_rate: float,
    dividends: bool,
) -> dict:
    """Everything that is said about one start."""
    ts = bars["ts"].to_numpy("float64")
    paid = _payments(ts, *amounts)
    own = _invested(bars, paid, side_rate, dividends)
    found = {
        "from": day(ts[0]),
        "to": day(ts[-1]),
        "payments": int((paid > 0).sum()),
        "paid_in": float(paid.sum()),
        **own,
        "without_dividends": _invested(bars, paid, side_rate, False) if dividends else None,
        "cash": None,
        "after_inflation": None,
        "inflation_problem": "",
    }
    if outside[RATE] is not None:
        found["cash"] = _in_cash(ts, paid, outside[RATE])
    if outside[PRICES] is not None:
        found["after_inflation"], found["inflation_problem"] = _after_inflation(
            ts, paid, outside[PRICES], own["value"]
        )
    return found


def _later(bars: pd.DataFrame, years: int) -> int | None:
    """The first bar `years` after the first one, when at least a year of bars follows it."""
    days = pd.to_datetime(bars["ts"], unit="s")
    at = int(days.searchsorted(days.iloc[0] + pd.DateOffset(years=years)))
    if at >= len(bars) or days.iloc[at] + pd.DateOffset(years=1) > days.iloc[-1]:
        return None
    return at


def _recorded(
    symbol: str, bars: pd.DataFrame, data: dict, options: dict, asked: tuple[str | None, str | None]
) -> str:
    """Write the one row, and say so; `asked` holds the first and the last day as the caller gave
    them, because the days in `options` move with the bars."""
    pct = data["commission_pct"]
    options = {**options, "commission_pct": pct}
    given = {"market": symbol, "from": asked[0], "to": asked[1]}
    return record(
        "grow",
        symbol,
        bars_facts(bars),
        options,
        look_key(bars, {"grow": symbol, **options}),
        costs={
            "on": pct > 0,
            "pct": pct,
            "from": data["commission_from"],
            "total": data["reading"]["commission"],
        },
        labels=[] if pct > 0 else ["costs-off"],
        settings_key=settings_key("grow", **{**options, **given}),
    )


def _worked_out(
    symbol: str, bars: pd.DataFrame, amounts: tuple[float, float], options: dict
) -> dict:
    with call("grow") as state:
        pct, source = cost_pct({"commission_pct": options["commission_pct"]})
    rate, cash_problem = _known(bars, RATE)
    index, inflation_problem = None, ""
    if options["after_inflation"]:
        index, inflation_problem = _known(bars, PRICES)

    def reading(at: int) -> dict:
        outside = {RATE: rate, PRICES: index}
        cut = {name: None if v is None else v[at:] for name, v in outside.items()}
        part = bars.iloc[at:].reset_index(drop=True)
        return _reading(part, cut, amounts, pct / 100.0, options["dividends"])

    starts = [at for years in LATER_STARTS if (at := _later(bars, years)) is not None]
    return {
        "symbol": symbol,
        "start_with": amounts[0],
        "monthly": amounts[1],
        "dividends": options["dividends"],
        "after_inflation": options["after_inflation"],
        "commission_pct": pct,
        "commission_from": source,
        "notes": [*state.notes, *_unknown_rates(rate), *data_flags(bars, ())[1]],
        "cash_problem": cash_problem,
        "inflation_problem": inflation_problem,
        "reading": reading(0),
        "later": [reading(at) for at in starts],
    }


def grow(
    symbol: str,
    *,
    monthly: float = 0,
    start_with: float = 0,
    start: str | None = None,
    end: str | None = None,
    dividends: bool = True,
    after_inflation: bool = True,
    commission_pct: float | None = None,
) -> Reading:
    """What money paid into one of 29 US names would have become.

    "What would 500 dollars a month in SPY since 1993 have become, after inflation?" is
    `print(grow("SPY", monthly=500))`. The text is for `print`; every figure is in `.data`.
    """
    try:
        amounts = _amount("start_with", start_with), _amount("monthly", monthly)
        if not any(amounts):
            raise ResearchError("Nothing is paid in. Give monthly= or start_with= in dollars.")
        symbol = str(symbol).upper().removesuffix("_LONG")
        bars = _bars(symbol, start, end)
    except (ResearchError, LocalDataError) as error:
        return Reading(str(error), {})
    options = {
        "start_with": amounts[0],
        "monthly": amounts[1],
        "from": day(bars["ts"].iloc[0]),
        "to": day(bars["ts"].iloc[-1]),
        "dividends": bool(dividends),
        "after_inflation": bool(after_inflation),
        "commission_pct": commission_pct,
    }
    data = _worked_out(symbol, bars, amounts, options)
    recorded = _recorded(symbol, bars, data, options, (start, end))
    return Reading(text_of(data, recorded), data)
