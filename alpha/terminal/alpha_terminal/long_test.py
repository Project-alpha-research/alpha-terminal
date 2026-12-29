"""One strategy on the long daily history, with dividends and interest on idle cash.

A prompt that leads here: "Test this on SPY since 1993, with dividends."

    from alpha_terminal.long_test import long_test
    print(long_test(SCRIPT, "SPY"))

Why it is built this way: prices alone leave out a large part of a result over 30 years, for the
strategy and for holding. So the bars carry the dividends and the rate, the accounting books both,
and the same strategy stands beside itself on prices alone and beside holding with the same income.
The run with the income is the one ledger row and the one try. The run on prices alone is inner
work: it is the same trades booked again, which chooses nothing. When its trades or its days differ,
the script read the new columns, and the text says so instead of showing two different strategies
side by side. A strategy puts its dividends into its next trade and plain holding keeps them as
cash, so one more row holds with the dividends put back into the fund. A script may
drop bars, such as warm-up rows, so holding covers only the bars it kept.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd
from lse_terminal.backtest.contract import BacktestError, Trade, parse_run_pin

from alpha_terminal.context import known_on
from alpha_terminal.engine.accounting import Account
from alpha_terminal.engine.benchmarks import hold, hold_put_back
from alpha_terminal.engine.clean import prepare
from alpha_terminal.engine.lookahead import suspected
from alpha_terminal.engine.recorded import load_run, warnings_of
from alpha_terminal.engine.runner import AlphaEngine, AlphaResult
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures
from alpha_terminal.engine.trials import TESTED_BEFORE
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long
from alpha_terminal.reports.labels import READING_LABELS
from alpha_terminal.reports.words import NOT_DEFINED, split_table
from alpha_terminal.text import Reading, cut, day, table

# The column of the bars that carries each income, and its words.
INCOME = {"dividend": "dividends", "cash_rate": "interest"}
READS_THEM = (
    "The script reads the dividends or the rate: without them its trades or its days differ, "
    "or it stops, so there are no rows on prices alone."
)
PUT_BACK = (
    "A strategy puts its dividends into its next trade. The first holding row keeps them as cash; "
    "the row 'put back' buys more of the fund at the open of the ex-date, without a commission."
)
SURVIVOR = "This name exists today; names that failed are not in these files."


@dataclass(frozen=True)
class _Test:
    """What is run, the same for the run with the income and the one on prices alone."""

    script: str
    symbol: str
    bars: pd.DataFrame
    options: dict
    files: dict[str, str] = field(default_factory=dict)  # side datasets of a recorded run

    @property
    def income(self) -> list[str]:
        return [column for column in INCOME if column in self.bars]


def _script_of(script: str | int) -> tuple[str, dict, dict[str, str]]:
    """The script, its params and its side files; a run number brings all three."""
    if isinstance(script, str):
        return script, {}, {}
    run = load_run(script)
    return run.script, run.params, run.files


def _pinned_to(symbol: str, script: str) -> str:
    """The script with its pin, when it has one, on the tested name: the kept script names it."""
    if parse_run_pin(script) is None:
        return script
    lines = script.splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if parse_run_pin(line))
    lines[at] = f"# run: {symbol} 1d\n"
    return "".join(lines)


def _bars(symbol: str, dividends: bool, cash: bool) -> pd.DataFrame:
    bars = load_long(symbol)
    if cash:
        try:
            bars = known_on(bars, ["DFF"]).rename(columns={"DFF": "cash_rate"})
        except LocalDataError as error:
            raise LocalDataError(
                f"{error} Send cash=False to test without interest on cash."
            ) from None
    return bars if dividends else bars.drop(columns="dividend")


def _income_words(income: list[str]) -> str:
    if not income:
        return "without dividends or interest"
    return "with " + " and ".join(INCOME[column] for column in income)


def _figures(growth: float | None, sharpe: float | None, fall: float | None, final: float) -> dict:
    return {
        "return_per_year_pct": growth,
        "sharpe": sharpe,
        "worst_fall_pct": fall,
        "final_equity": final,
    }


def _figures_of(booked: Account | AlphaResult, capital: float) -> dict:
    found = curve_figures(booked.equity_curve, capital, booked.final_equity)
    return _figures(*found, booked.final_equity)


def _shape(trades: list[Trade]) -> list[tuple]:
    return [(t.entry_ts, t.exit_ts, t.entry_price, t.exit_price, t.direction) for t in trades]


def _kept(window: pd.DataFrame, result: AlphaResult) -> pd.DataFrame:
    """The bars that the script left in its frame: holding must cover the days of the strategy."""
    return window[window["ts"].isin([ts for ts, _ in result.equity_curve])]


def _with_rows(window: pd.DataFrame, result: AlphaResult) -> dict[str, dict]:
    """The strategy and holding as the outside run booked them."""
    stats, capital = result.stats, result.initial_capital
    final = hold(_kept(window, result), capital, stats["alphaCostPct"] / 100).final_equity
    own = (stats.get("alphaReturnPerYearPct"), stats["sharpeRatio"], stats["maxDrawdownPct"])
    held = ("alphaHoldReturnPerYearPct", "alphaHoldSharpe", "alphaHoldMaxDrawdownPct")
    return {
        "strategy": _figures(*own, result.final_equity),
        "holding": _figures(*map(stats.get, held), final),
    }


def _put_back_row(kept: pd.DataFrame, result: AlphaResult) -> dict[str, dict]:
    """Holding with its dividends put back into the fund; no row when the fund paid none."""
    if "dividend" not in kept or not kept["dividend"].any():
        return {}
    capital = result.initial_capital
    held = hold_put_back(kept, capital, result.stats["alphaCostPct"] / 100)
    return {"holding put back": _figures_of(held, capital)}


def _window(test: _Test) -> pd.DataFrame:
    """The bars as an outside run cleans and cuts them; an inner run cleans nothing itself."""
    with call("run"):
        cleaned = prepare(test.bars, test.symbol, test.script)
        return AlphaEngine()._window(cleaned, test.options)


def _on_prices(test: _Test, window: pd.DataFrame, first: AlphaResult) -> dict[str, dict] | None:
    """Both rows without the income; None when the script read the columns that carry it."""
    capital, rate = first.initial_capital, first.stats["alphaCostPct"] / 100
    window = window.drop(columns=test.income)
    # The window is cut already.
    options = {k: v for k, v in test.options.items() if k not in ("from", "to")}
    with call("run"):
        try:
            again = AlphaEngine().run(test.script, window, test.symbol, "1d", options, test.files)
        except BacktestError:
            return None
        kept = _kept(window, again)
        same_days = kept["ts"].equals(_kept(window, first)["ts"])
        if not same_days or _shape(again.trades) != _shape(first.trades):
            return None
        held = hold(kept, capital, rate)
    return {"strategy": _figures_of(again, capital), "holding": _figures_of(held, capital)}


def _table(rows: Mapping[str, dict], words: str) -> str:
    said = {"with": words, "without": "on prices alone", "put back": "dividends put back"}
    lines = [["", "Return a year", "Sharpe", "Worst fall"]]
    for name, row in rows.items():
        who, _, income = name.partition(" ")
        cells = [
            NOT_DEFINED if row[key] is None else f"{row[key]:{form}}{unit}"
            for key, form, unit in (
                ("return_per_year_pct", ".1f", "%"),
                ("sharpe", ".2f", ""),
                ("worst_fall_pct", ".1f", "%"),
            )
        ]
        lines.append([f"{who.capitalize()}, {said[income]}", *cells])
    return table(lines)


def _no_rate(window: pd.DataFrame) -> int:
    """The bars on which idle cash earns nothing, because no rate was known."""
    return int(window["cash_rate"].isna().sum()) if "cash_rate" in window else 0


def _doubts(window: pd.DataFrame, stats: Mapping) -> list[str]:
    """What the owner must know about the run before its figures are read."""
    flagged = {
        "lookahead-suspected": suspected(stats),
        "fills-outside-bar": stats.get("alphaFillsOutsideBar"),
    }
    labels = [label for label, count in flagged.items() if count]
    lines = warnings_of({"labels": labels, "readings": stats})
    if missing := _no_rate(window):
        lines.append(
            f"No Fed funds rate is known on {missing} of the {len(window)} bars; idle cash "
            "earns nothing there."
        )
    return lines


def _income_lines(stats: Mapping) -> list[str]:
    keys = ("alphaDividends", "alphaCashInterest")
    return [f"{READING_LABELS[key]}: {stats[key]:,.2f} dollars." for key in keys if key in stats]


def _record_words(stats: Mapping) -> str:
    tries = stats["alphaTrialCount"]
    said = f"Run {stats['alphaRunId']}; {tries} {'try' if tries == 1 else 'tries'} on this market."
    # The engine keeps its notes in one text; none of them holds the mark between them.
    notes = stats["alphaNotes"].split("; ")
    return "\n".join([said, *(one for one in notes if one.startswith(TESTED_BEFORE))])


def _text(
    test: _Test, window: pd.DataFrame, result: AlphaResult, rows: dict[str, dict], read_them: bool
) -> str:
    stats, curve, income = result.stats, result.equity_curve, test.income
    lead = [READS_THEM] if read_them else []
    if not stats["alphaRunId"]:
        # The engine puts the reason first in its notes.
        lead.append(cut(stats["alphaNotes"], 400))
    first, last = curve[0][0], curve[-1][0]
    split = split_table({"readings": stats, "bars_from": first, "bars_to": last})
    pct = stats["alphaCostPct"]
    put_back = "holding put back" in rows
    holding_earns = (
        "Holding earns it too, on the dividends that it keeps as cash."
        if put_back
        else "Holding earns none, because all its money is invested."
    )
    limits = [
        "Dividends are paid on the ex-date here; in life they come some weeks later."
        if "dividend" in income
        else "",
        "Taxes are left out.",
        "Idle cash earns the Fed funds rate, which a broker may not pay in full. " + holding_earns
        if "cash_rate" in income
        else "",
    ]
    return "\n".join(
        [
            *lead,
            f"{test.symbol}, {len(curve):,} daily bars from {day(first)} to {day(last)}, from "
            "files on this computer (Yahoo Finance, regular trading hours).",
            *_doubts(_kept(window, result), stats),
            "",
            _table(rows, _income_words(income)),
            *([PUT_BACK] if put_back else []),
            "",
            f"The strategy {_income_words(income)}, its earlier part beside its recent part:",
            split or "",
            "",
            *_income_lines(stats),
            f"Trades: {stats['totalTrades']}.",
            f"Commission: {pct:g}% a side." if pct > 0 else "Commission: 0, so not after costs.",
            *([_record_words(stats)] if stats["alphaRunId"] else []),
            " ".join(sentence for sentence in limits if sentence),
            SURVIVOR,
        ]
    )


def _recorded(
    script: str | int,
    symbol: str,
    *,
    params: Mapping | None = None,
    start: str | None = None,
    end: str | None = None,
    dividends: bool = True,
    cash: bool = True,
    commission_pct: float | None = None,
) -> tuple[_Test, AlphaResult]:
    """What was run, and the one run that the ledger holds."""
    symbol = symbol.strip().upper().removesuffix("_LONG")
    code, own_params, files = _script_of(script)
    bars = _bars(symbol, dividends, cash)
    income = [column for column in INCOME if column in bars]
    options = {
        "from": start,
        "to": end,
        "params": dict(own_params if params is None else params),
        "commission_pct": commission_pct,
        "alpha_data_source": (
            f"{symbol}, {day(bars['ts'].iloc[0])} to {day(bars['ts'].iloc[-1])}, "
            f"files on this computer, Yahoo Finance, {_income_words(income)}"
        ),
    }
    test = _Test(_pinned_to(symbol, code), symbol, bars, options, files)
    return test, AlphaEngine().run(test.script, bars, symbol, "1d", options, files)


@dataclass(frozen=True)
class LongRun:
    """The figures of one recorded test, and holding on the same bars: a row of a table."""

    result: AlphaResult
    held: Account
    bars_from: int  # the first bar of the window; a script may drop its first bars
    no_rate: int  # the bars on which idle cash earns nothing, because no rate was known


def long_run(script: str, symbol: str, *, start: str | None = None) -> LongRun:
    """The recorded run of `long_test`, without its text and its second run on prices alone."""
    test, result = _recorded(script, symbol, start=start)
    window = _window(test)
    kept = _kept(window, result)
    held = hold(kept, result.initial_capital, result.stats["alphaCostPct"] / 100)
    return LongRun(result, held, int(window["ts"].iloc[0]), _no_rate(kept))


def long_test(
    script: str | int,
    symbol: str,
    *,
    params: Mapping | None = None,
    start: str | None = None,
    end: str | None = None,
    dividends: bool = True,
    cash: bool = True,
    commission_pct: float | None = None,
) -> Reading:
    """Test a strategy script, or the script of a run by its number, on all of a long history.

    `dividends` and `cash` switch the two incomes. `start` and `end` are days such as "2005-01-01".
    `data["rows"]` holds the figures of the table, `data["stats"]` all readings of the run.
    """
    test, result = _recorded(
        script,
        symbol,
        params=params,
        start=start,
        end=end,
        dividends=dividends,
        cash=cash,
        commission_pct=commission_pct,
    )
    income = test.income
    window = _window(test)
    kind = "with" if income else "without"
    rows = {f"{who} {kind}": row for who, row in _with_rows(window, result).items()}
    rows |= _put_back_row(_kept(window, result), result)
    plain = _on_prices(test, window, result) if income else {}
    rows |= {f"{who} without": row for who, row in (plain or {}).items()}
    data = {
        "rows": rows,
        "run": result.stats["alphaRunId"],
        "dividends": result.stats.get("alphaDividends"),
        "interest": result.stats.get("alphaCashInterest"),
        "stats": result.stats,
    }
    return Reading(_text(test, window, result, rows, plain is None), data)
