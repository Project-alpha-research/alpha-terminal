"""Buying the cheap one of two markets and selling the other short, after all costs and borrowing.

Example prompt: "Would buying the cheap one of gold and silver and selling the other have worked
after costs?"

Why it is built this way: the trades and the account come from `pair_book`, and the bars and their
common days are those of `two_markets`, so both calls speak of the same days. This module sets the
two rules beside holding, shows where the money went, and records one look. The look counts two
tries, one for each rule that a person can keep. The pair is named in alphabetical order in the
ledger, because asked the other way round it is the same test.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from alpha_terminal.engine import state
from alpha_terminal.engine.benchmarks import hold
from alpha_terminal.engine.clean import contract_note, dividend_note
from alpha_terminal.engine.costs import cost_note, cost_pct
from alpha_terminal.engine.data_flags import fault_lines, panel_faults
from alpha_terminal.engine.ledger import market_key
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.run_store import result_payload, store_result
from alpha_terminal.engine.split import UNDEFINED, split_reading
from alpha_terminal.engine.stats import curve_figures, measured_bars_per_year, sharpe_per_bar
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research.correlations import NAME, not_read, prices_key, read_markets
from alpha_terminal.research.pair import common
from alpha_terminal.research.pair_book import NEEDED, USUAL, YEAR, Costs, PairBook, Prices, run
from alpha_terminal.setup_lab.study import record
from alpha_terminal.text import Reading, cut, day, table

KIND = "pair_trade"
CHOSEN = "distance chosen each year from the year before"
FIXED = f"always {USUAL:.1f}"
DAY = 86_400
RULE = (
    "The rule: when the ratio is far from its mean of the year before, half the account buys the "
    "cheap one and half sells the dear one short, at the next open. It ends when the ratio is "
    "back at that mean, or with the year. A distance of 1 is one standard deviation of that year."
)
WORDS = (
    "Dividends that a short seller must pay are not in it.",
    "You chose these two markets knowing how they moved. "
    "The distance chosen each year used only the year before.",
    "Daily bars are UTC days with extended hours; survivors only. No order is sent.",
)
TRIES = (
    "this test counts as 2 tries, however often you run it, because you can keep either rule. "
    "The yearly choice was made before the year it is judged on, so it counts as one rule."
)


def _name(symbol: str) -> str:
    """The market as the ledger counts it: SPY_LONG is SPY."""
    return market_key(symbol, "1d").partition("|")[0]


def _prices(first: pd.DataFrame, second: pd.DataFrame) -> Prices:
    sides = [frame[name].to_numpy(dtype=float) for frame in (first, second) for name in frame]
    return Prices(*sides, day=first.index.as_unit("s").asi8 // DAY)


# --- the figures ----------------------------------------------------------------------------------


def _figures(book: PairBook, prices: Prices, stamps: np.ndarray, capital: float) -> dict:
    """The columns of one rule; None for a figure that is not defined."""
    equity = book.equity * capital
    payload = result_payload(stamps, equity, [], capital, measured_bars_per_year(stamps))
    curve = np.c_[stamps, equity].tolist()
    year, yearly, fall = curve_figures(curve, capital, float(equity[-1]))
    per_bar = sharpe_per_bar(np.array(payload["returns"]))
    made = book.trades
    return {
        "trades": len(made),
        "year_pct": year,
        "sharpe": None if per_bar is None else yearly,
        "per_bar": per_bar,
        "worst_fall_pct": fall,
        "gained": float(np.mean([t.net > 0 for t in made])) if made else None,
        "days": float(np.mean([prices.day[t.exit] - prices.day[t.entry] for t in made]))
        if made
        else None,
        "farthest": book.farthest,
        "curve": curve,
        "payload": payload,
    }


def _held(bars: pd.DataFrame, stamps: np.ndarray, capital: float, side: float) -> dict:
    """Holding one market from the first traded day on, with the same commission."""
    account = hold(bars.iloc[YEAR:].assign(ts=stamps), capital, side)
    names = ("year_pct", "sharpe", "worst_fall_pct")
    figures = curve_figures(account.equity_curve, capital, account.final_equity)
    return dict(zip(names, figures, strict=True))


def _trades(book: PairBook, prices: Prices, symbols: tuple[str, str]) -> list[dict]:
    """Each trade by its days, the market it bought, and its money in percent of the account."""
    return [
        {
            "entry": day(float(prices.day[t.entry]) * DAY),
            "exit": day(float(prices.day[t.exit]) * DAY),
            "side": "first" if t.long_first else "second",
            "bought": symbols[0] if t.long_first else symbols[1],
            "before_pct": t.gross * 100,
            "commission_pct": t.costs * 100,
            "borrow_pct": t.borrow * 100,
            "after_pct": t.net * 100,
        }
        for t in book.trades
    ]


def _money(book: PairBook) -> dict[str, float]:
    """Where the money went: sums over the trades, in percent of the account."""
    return {
        "before": sum(t.gross for t in book.trades) * 100,
        "commission": sum(t.costs for t in book.trades) * 100,
        "borrow": sum(t.borrow for t in book.trades) * 100,
        "after": sum(t.net for t in book.trades) * 100,
    }


# --- the text -------------------------------------------------------------------------------------


def _shown(value: float | None, form: str = "z.2f", unit: str = "") -> str:
    return NOT_DEFINED if value is None else f"{value:{form}}{unit}"


def _row(name: str, row: Mapping) -> list[str]:
    cells = [name, _shown(row["year_pct"], "z.1f", "%"), _shown(row["sharpe"])]
    cells.append(_shown(row["worst_fall_pct"], ".1f", "%"))
    if "trades" not in row:
        return [*cells, "", "", ""]
    gained = "" if row["gained"] is None else f"{row['gained']:.0%}"
    held = "" if row["days"] is None else f"{row['days']:.0f}"
    return [*cells, f"{row['trades']:,}", gained, held]


def _part(split: Mapping, side: str) -> dict:
    return {
        "year_pct": split[f"alpha{side}ReturnPerYearPct"],
        "sharpe": split[f"alpha{side}Sharpe"],
        "worst_fall_pct": split[f"alpha{side}MaxDrawdownPct"],
    }


def _table(data: Mapping) -> str:
    split = data["split"]
    cuts = (("Earlier", "to"), ("Recent", "from"))
    return table(
        [
            ["", "a year", "Sharpe", "worst fall", "trades", "gained", "mean days"],
            *(_row(name, row) for name, row in data["rows"].items()),
            *(_row(f"holding {cut(s, NAME)}", row) for s, row in data["holding"]),
            *(
                _row(f"first row, {side.lower()} part ({word} {split['alphaSplitDate']})", part)
                for side, word in cuts
                for part in [_part(split, side)]
            ),
        ]
    )


def _no_trade_lines(rows: Mapping) -> list[str]:
    return [
        f"{name}: no trade was made; the largest distance seen was {row['farthest']:.1f}."
        for name, row in rows.items()
        if not row["trades"]
    ]


def _money_lines(paid: Mapping) -> list[str]:
    return [
        "Where the money went in the first row, summed over its trades, in percent of the account: "
        f"before costs {paid['before']:+z.2f}%, commission {-paid['commission']:+z.2f}%, borrow "
        f"{-paid['borrow']:+z.2f}%, after costs {paid['after']:+z.2f}%.",
        "Each trade has four orders: two in, two out. Each trade is in percent of the account at "
        "its start, so the sum is not the compounded return.",
    ]


def _text(data: Mapping) -> str:
    names = [cut(symbol, NAME) for symbol in data["symbols"]]
    levels = ", ".join(f"{level:.1f}" for level in data["levels"])
    lines = [
        f"{names[0]} and {names[1]}: {data['bar_count']:,} common days, {day(data['bars_from'])} "
        f"to {day(data['bars_to'])}; traded from {data['traded_from']}.",
        RULE,
        _table(data),
        *_no_trade_lines(data["rows"]),
        f"Distances taken in the first row, one a year: {levels}.",
        *(_money_lines(data["money"]) if data["rows"][CHOSEN]["trades"] else []),
        cost_note(data["commission_pct"], data["commission_from"]),
        f"The borrow cost of {data['borrow_shown']}% a year is an assumption. Your broker sets it, "
        "and some shares cannot be borrowed.",
        *WORDS,
        *fault_lines(data["faults"], len(data["symbols"]), held="trade"),
        *data["notes"],
    ]
    if data["run_id"]:
        said = f"Recorded as run {data['run_id']}; {TRIES}"
        lines.append(data["repeat"].counted(data["run_id"], said))
    return "\n".join(lines)


# --- the call -------------------------------------------------------------------------------------


def _wrong_setting(borrow_pct: object, capital: object) -> str:
    """What to change in the settings; empty when they can be used."""
    if not (isinstance(borrow_pct, Real) and math.isfinite(borrow_pct) and borrow_pct >= 0):
        return "Give borrow_pct as a number of 0 or more, in percent a year."
    if not (isinstance(capital, Real) and math.isfinite(capital) and capital > 0):
        return "Give capital as an amount of money above 0."
    return ""


def _measured(
    bars: Mapping[str, pd.DataFrame], prices: Prices, costs: Costs, capital: float
) -> dict | None:
    """Every figure of the text; `None` when the common days are too few."""
    chosen, fixed = run(prices, costs), run(prices, costs, level=USUAL)
    if chosen is None or fixed is None:
        return None
    stamps, symbols = prices.day[YEAR:] * DAY, tuple(bars)
    books = {CHOSEN: chosen, FIXED: fixed}
    rows = {name: _figures(book, prices, stamps, capital) for name, book in books.items()}
    curve = [row.pop("curve") for row in rows.values()][0]
    payload = [row.pop("payload") for row in rows.values()][0]
    split, said = split_reading(curve, [])
    return {
        "rows": rows,
        "trades": {name: _trades(book, prices, symbols) for name, book in books.items()},
        "levels": chosen.levels,
        "money": _money(chosen),
        "holding": [(s, _held(frame, stamps, capital, costs.side)) for s, frame in bars.items()],
        "split": split,
        "split_notes": [UNDEFINED] if UNDEFINED in said else [],
        "traded_from": day(float(stamps[0])),
        "payload": payload,
    }


def _facts(bars: Mapping[str, pd.DataFrame], days: np.ndarray) -> dict:
    return {
        "symbol": "+".join(sorted(map(_name, bars))),
        "symbols": list(bars),
        "bars_from": int(days[0]) * DAY,
        "bars_to": int(days[-1]) * DAY,
        "bar_count": len(days),
        "warmup": YEAR,
        "seed": 0,
    }


def _faults(
    frames: Mapping[str, pd.DataFrame], days: np.ndarray, trades: Mapping[str, list[dict]]
) -> dict[str, list[dict]]:
    """The jumps and the gaps of both markets in the time of their common days.

    Each on its own bars: from Friday to Monday is no one-day move of a coin beside a stock. A
    trade of either rule counts, and holds both markets.
    """
    first, last = (pd.Timestamp(int(at) * DAY, unit="s") for at in (days[0], days[-1]))
    closes = pd.DataFrame({name: frame["close"] for name, frame in frames.items()})
    spans = [
        (int(pd.Timestamp(t["entry"]).timestamp()), int(pd.Timestamp(t["exit"]).timestamp()))
        for made in trades.values()
        for t in made
    ]
    return panel_faults(closes.loc[first:last], dict.fromkeys(closes, spans))


def _bar_notes(symbols: tuple[str, str]) -> list[str]:
    """What the bars of either market leave out, each sentence once."""
    said = [note(symbol, None) for note in (dividend_note, contract_note) for symbol in symbols]
    return [sentence for sentence in dict.fromkeys(said) if sentence]


def _record(data: dict, bars: Mapping[str, pd.DataFrame], borrow: float, capital: float) -> None:
    """Keep the first row's daily account and write the one ledger row; a failure is a note."""
    try:
        stored = store_result(data.pop("payload"))
    except OSError as error:
        stored = None
        data["notes"].append(f"The daily account could not be stored ({error}).")
    # In the ledger's order, so that the pair asked the other way round is the same look. The
    # capital is not in the key: it changes no return.
    ordered = {_name(symbol): bars[symbol] for symbol in sorted(bars, key=_name)}
    key = prices_key(f"{KIND}|{data['commission_pct']}|{borrow}", pd.concat(ordered, axis=1))
    per_bar = [row["per_bar"] for row in data["rows"].values()]
    record(
        KIND,
        data,
        len(data["rows"]),
        {"borrow_pct": borrow, "capital": capital},
        key,
        readings={"sharpeRatio": data["rows"][CHOSEN]["sharpe"]},
        variant_sharpes=[value for value in per_bar if value is not None],
        result_sha256=stored,
        settings_key=settings_key(
            KIND,
            markets=data["symbols"],
            borrow_pct=borrow,
            commission_pct=data["commission_pct"],
            capital=capital,
        ),
    )


def pair_trade(
    first: str,
    second: str,
    *,
    borrow_pct: float = 1.0,
    commission_pct: float | None = None,
    capital: float = 100_000,
) -> Reading:
    """Buy the cheap one of two markets and sell the other short, after commission and borrowing.

    `from alpha_terminal.research.pair_trade import pair_trade; print(pair_trade("GLD", "SLV"))`

    `borrow_pct` is what the shares sold short cost, in percent a year, and `commission_pct` what
    each order costs, in percent of its value.
    """
    if wrong := _wrong_setting(borrow_pct, capital):
        return Reading(wrong, {})
    if _name(first) == _name(second):
        same = f"Name two different markets; here both are {cut(first, NAME)}."
        return Reading(same, {})
    frames, unread, said = read_markets([first, second])
    if unread:
        return Reading(f"Two markets are needed. {not_read(unread)}", {})
    bars = dict(zip((first, second), common(frames[first], frames[second]), strict=True))
    prices, borrow, money = _prices(*bars.values()), float(borrow_pct), float(capital)
    with state.call(KIND) as made:
        pct, source = cost_pct({"commission_pct": commission_pct})
        found = _measured(bars, prices, Costs(side=pct / 100, borrow=borrow / 100), money)
    if found is None:
        few = (
            f"{cut(first, NAME)} and {cut(second, NAME)} have {len(prices.day)} days in common; "
            f"{NEEDED} are needed: {YEAR} to measure the ratio and {NEEDED - YEAR} to trade it."
        )
        return Reading(few, {})
    data = _facts(bars, prices.day) | found
    data |= {"commission_pct": pct, "commission_from": source}
    data["faults"] = _faults(frames, prices.day, data["trades"])
    data["borrow_shown"] = f"{borrow:.1f}" if round(borrow, 1) == borrow else f"{borrow:g}"
    data["notes"] = [*made.notes, *said, *data.pop("split_notes"), *_bar_notes((first, second))]
    _record(data, bars, borrow, money)
    return Reading(_text(data), data)
