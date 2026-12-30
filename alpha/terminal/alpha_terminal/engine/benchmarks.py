"""A backtest beside holding the market, and beside its own trades on random dates.

Why it is built this way: a result alone cannot say whether the dates of the trades added
anything. So the random side keeps everything else of the strategy (number of trades, directions,
holding lengths in bars, size as a share of the account, commission) and moves only the start bars
and the order. The order must be random too: a rule that is nearly always in the market leaves few
free bars, so trades in their own order would stay near their own dates, mostly earlier, and catch
the move that later gave their signal. Both sides use the same bars and the accounting convention of
`engine.accounting`: the size is taken at the price and each side's fee is charged on top. It is a
reading: no figure here decides anything.

A random trade enters at a bar's open and leaves at the open `holding` bars later. A same-bar trade
leaves at its bar's close, or at the open when it was booked there. The strategy's own return is
worked out the same way before the two are compared, so fills of its own cannot tilt the comparison;
when it has such fills, that return is a reading of its own.

Trades that held no money are left out. Trades that overlap share one account, so they move as one
block, a chain: the distances inside it stay, and its result is the sum of theirs over the account
at its start.

On bars that carry dividends, holding puts each one back into the fund, because a strategy puts its
dividends into its next trade: kept as cash, they would make each strategy on a long history look
better beside holding than it is. The random side works with price ratios only, so there the
strategy's trades are first booked again on prices alone.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import FILL_TOLERANCE, Account, account
from alpha_terminal.engine.held import NOTHING
from alpha_terminal.engine.split import split_reading
from alpha_terminal.engine.stats import annual_return, curve_figures, measured_bars_per_year

DRAWS = 1000
INCOME_COLUMNS = ("dividend", "cash_rate")
PRICES_ONLY = "Both sides of this comparison leave dividends and interest out."
RANDOM_DATES = "Random dates: "
HOLDING = " Holding the market made "
# Relative: the same trades in another order differ by rounding alone, and that beats nothing.
SAME_GROWTH = 1e-10
PUTS_BACK = "Holding puts each dividend back into the fund at the open of its ex-date."


class NoPlacement(ValueError):
    """The trades cannot be placed on random dates; the message says why in plain words."""


def dividends_put_back(df: pd.DataFrame) -> pd.DataFrame:
    """The bars of a holder whose dividends each buy more of the fund at the open of the ex-date.

    The prices grow by the shares bought, so the one accounting books this too. The first bar's
    dividend belongs to those who held before it. The new shares pay no commission when bought.
    All the money stays invested, so a cash rate has nothing to add and goes with the dividends.
    """
    if "dividend" not in df:
        return df
    bought = df["dividend"] / df["open"]
    bought.iloc[0] = 0.0
    prices = ["open", "high", "low", "close"]
    bars = df.drop(columns=[column for column in INCOME_COLUMNS if column in df])
    bars[prices] = bars[prices].mul((1.0 + bought).cumprod(), axis=0)
    return bars


def hold(df: pd.DataFrame, capital: float, side_rate: float) -> Account:
    """Buy at the first bar's open, sell at the last bar's close, with the whole account.

    Each dividend on the bars is put back into the fund.
    """
    df = dividends_put_back(df)
    ts, last = df["ts"].to_numpy(dtype="int64"), len(df) - 1
    trade = Trade(
        entry_ts=int(ts[0]),
        exit_ts=int(ts[last]),
        direction="long",
        entry_price=float(df["open"].iloc[0]),
        exit_price=float(df["close"].iloc[last]),
        qty=float("nan"),
        pnl=0.0,
        pnl_pct=0.0,
        bars_held=last,
    )
    trade._entry_i, trade._exit_i = 0, last  # type: ignore[attr-defined]
    return account([trade], df, capital, side_rate)


def _entries(trades: Sequence[Trade]) -> np.ndarray:
    return np.array([t._entry_i for t in trades])  # type: ignore[attr-defined]


def _exits(trades: Sequence[Trade]) -> np.ndarray:
    return np.array([t._exit_i for t in trades])  # type: ignore[attr-defined]


def _chain_firsts(trades: Sequence[Trade]) -> np.ndarray:
    """For each trade the place of the first trade of its chain; alone, it is its own first.

    A trade that enters before the latest exit so far belongs to the chain. A same-bar trade fills
    its bar, so a trade that enters on that bar overlaps it.
    """
    entries, place = _entries(trades), np.arange(len(trades))
    latest = np.maximum.accumulate(np.maximum(_exits(trades), entries + 1))
    starts = np.r_[True, entries[1:] >= latest[:-1]]
    return np.maximum.accumulate(np.where(starts, place, 0))


def shares(trades: Sequence[Trade], capital: float) -> np.ndarray:
    """Each booked trade's size over the account at the start of its chain."""
    before = capital + np.r_[0.0, np.cumsum([t.pnl for t in trades])[:-1]]
    before = before[_chain_firsts(trades)]
    size = np.array([t.qty * t.entry_price for t in trades], dtype="float64")
    return np.where(before > 0, size / np.where(before > 0, before, 1.0), 0.0)


def placements(holding: np.ndarray, n_bars: int, draws: int, rng: np.random.Generator):
    """Start bars, one row per draw and one column per chain, uniformly over all orders and all
    placements without overlap.

    `holding` has one length for each chain. A chain takes `holding` bars (a same-bar trade takes
    its one bar) and the next may start where it ends. The spare bars are shared between the gaps
    by choosing where the chains stand among `spare + chains` positions, which gives every placement
    the same chance. The order is random because the own order with few spare bars would keep each
    chain near its own dates, which came after what the rule saw: no random dates at all.
    """
    count = len(holding)
    width = np.maximum(holding, 1)
    free = n_bars - int(width.sum())
    # A last trade held over bars also needs the bar whose open it leaves at.
    if free < int(holding[-1] > 0):
        raise NoPlacement("the trades do not fit into the bars one after another")
    # Any chain can come to stand last, so one held over bars keeps that bar free in every draw.
    spare = free - int((holding > 0).any())
    if spare < 0 or (spare == 0 and count == 1):
        raise NoPlacement("the trades fill all the bars")
    picks = np.stack(
        [np.sort(rng.choice(spare + count, count, replace=False)) for _ in range(draws)]
    )
    order = rng.permuted(np.tile(np.arange(count), (draws, 1)), axis=1)
    taken = width[order]
    starts = np.empty_like(picks)
    in_place = picks - np.arange(count) + np.cumsum(taken, axis=1) - taken
    np.put_along_axis(starts, order, in_place, axis=1)
    return starts


def _random_entries(trades: Sequence[Trade], n_bars: int, seed_text: str) -> np.ndarray:
    """The entry bar of each trade, one row per draw."""
    entries, firsts = _entries(trades), _chain_firsts(trades)
    leads, chain = np.unique(firsts, return_inverse=True)
    lengths = np.maximum.reduceat(_exits(trades), leads) - entries[leads]
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest(), "big")
    starts = placements(lengths, n_bars, DRAWS, np.random.default_rng(seed))
    return starts[:, chain] + entries - entries[firsts]


def _random_dates(
    trades: Sequence[Trade], df: pd.DataFrame, capital: float, side_rate: float, seed_text: str
) -> dict:
    drawn_entries = _random_entries(trades, len(df), seed_text)
    entries, exits = _entries(trades), _exits(trades)
    holding, leads = exits - entries, np.unique(_chain_firsts(trades))
    opens = df["open"].to_numpy(dtype="float64")
    closes = df["close"].to_numpy(dtype="float64")
    sign = np.array([1.0 if t.direction == "long" else -1.0 for t in trades])
    size = shares(trades, capital)

    def at_open(prices: list[float], places: np.ndarray) -> np.ndarray:
        return np.isclose(prices, opens[places], rtol=FILL_TOLERANCE, atol=0.0)

    left_at_open = at_open([t.exit_price for t in trades], exits)
    own_prices = not (left_at_open & at_open([t.entry_price for t in trades], entries)).all()

    def growth(at: np.ndarray) -> np.ndarray:
        leave = np.where((holding > 0) | left_at_open, opens[at + holding], closes[at])
        ratio = leave / opens[at]
        result = size * (sign * (ratio - 1.0) - side_rate - side_rate * ratio)
        factor = 1.0 + np.add.reduceat(result, leads, axis=-1)
        # An account that lost everything stays at nothing.
        return np.prod(np.maximum(factor, 0.0), axis=-1)

    per_year = measured_bars_per_year(df["ts"].to_numpy(dtype="float64"))
    own, drawn = growth(entries), growth(drawn_entries)
    yearly = np.array([annual_return(1.0, g, len(df), per_year) for g in drawn])
    with np.errstate(invalid="ignore"):
        low, middle, high = np.percentile(yearly, [5, 50, 95])
    dates = annual_return(1.0, own, len(df), per_year) if own_prices else None
    return {
        "alphaRandomDraws": DRAWS,
        "alphaRandomReturnPerYearPct": float(middle),
        "alphaRandomLowPct": float(low),
        "alphaRandomHighPct": float(high),
        "alphaRandomBeatPct": float((own > drawn * (1.0 + SAME_GROWTH)).mean() * 100.0),
        **({} if dates is None else {"alphaDatesReturnPerYearPct": dates}),
    }


def _without_income(
    trades: Sequence[Trade], df: pd.DataFrame, capital: float, side_rate: float
) -> tuple[Sequence[Trade], pd.DataFrame]:
    """The trades and the bars on prices alone: income made the booked sizes larger."""
    carried = [column for column in INCOME_COLUMNS if column in df]
    if not carried:
        return trades, df
    copies, plain = [copy.copy(t) for t in trades], df.drop(columns=carried)
    for trade in copies:
        trade.qty = trade._asked_qty  # type: ignore[attr-defined]
    account(copies, plain, capital, side_rate)
    return copies, plain


def _left_out(empty: int) -> str:
    if not empty:
        return ""
    count = (
        "1 trade held no money and is" if empty == 1 else f"{empty} trades held no money and are"
    )
    return f" {count} left out here."


def _words(found: dict, extra: str) -> list[str]:
    needed = ("alphaRandomReturnPerYearPct", "alphaRandomLowPct", "alphaRandomHighPct")
    if not all(key in found for key in (*needed, "alphaHoldReturnPerYearPct")):
        return []
    middle, low, high = (found[key] for key in needed)
    beat = f"{found['alphaRandomBeatPct']:.0f}% of them"
    if "alphaDatesReturnPerYearPct" in found:
        compared = (
            f". Its own dates with the same fills made {found['alphaDatesReturnPerYearPct']:.1f}% "
            f"a year and beat {beat}; the run also has prices of its own."
        )
    else:
        compared = f"; the strategy beat {beat}."
    parts = ""
    if "alphaHoldEarlierReturnPerYearPct" in found:
        parts = (
            f": {found['alphaHoldEarlierReturnPerYearPct']:.1f}% in the earlier part and "
            f"{found['alphaHoldRecentReturnPerYearPct']:.1f}% in the recent part"
        )
    return [
        f"{RANDOM_DATES}the same trades in a random order on random dates made {middle:.1f}% "
        f"a year (middle), from {low:.1f}% to {high:.1f}%{compared}{extra}{HOLDING}"
        f"{found['alphaHoldReturnPerYearPct']:.1f}% a year{parts}."
    ]


def random_dates_said(notes: str) -> str:
    """What the joined notes of a run say of its random dates, without holding; "" for nothing.

    Read back and not made again: only the run knew how many trades it left out.
    """
    _, found, said = notes.partition(RANDOM_DATES)
    # The reason that none were drawn is a note of its own; the sentence itself can hold a "; ".
    end = "; " if said.startswith("not computed") else HOLDING
    return found + said.partition(end)[0]


def _hold_parts(held: Account, capital: float) -> dict:
    """Holding in the two parts of the strategy's own split reading; its sentences are not said."""
    split, _ = split_reading(held.equity_curve, [], capital)
    if not split["alphaSplitDate"]:
        return {}
    return {
        f"alphaHold{part}{name}": split[f"alpha{part}{name}"]
        for name in ("ReturnPerYearPct", "Sharpe", "MaxDrawdownPct")
        for part in ("Earlier", "Recent")
    }


def compare(
    trades: Sequence[Trade],
    df: pd.DataFrame,
    booked: Account,
    capital: float,
    side_rate: float,
    seed_text: str,
) -> tuple[dict, list[str]]:
    """The flat readings of both comparisons and their sentences, for trades `account` booked."""
    held = hold(df, capital, side_rate)
    per_year, sharpe, fall = curve_figures(held.equity_curve, capital, held.final_equity)
    own = curve_figures(booked.equity_curve, capital, booked.final_equity)
    found = {
        "alphaReturnPerYearPct": own[0],
        "alphaHoldReturnPerYearPct": per_year,
        "alphaHoldSharpe": sharpe,
        "alphaHoldMaxDrawdownPct": fall,
        **_hold_parts(held, capital),
    }
    sentences: list[str] = []
    placed, plain = _without_income(trades, df, capital, side_rate)
    with_money = [t for t in placed if t.qty * t.entry_price > NOTHING * capital]
    left_out = _left_out(len(placed) - len(with_money))
    if with_money:
        try:
            found |= _random_dates(with_money, plain, capital, side_rate, seed_text)
        except NoPlacement as why:
            sentences.append(f"{RANDOM_DATES}not computed, because {why}.{left_out}")
    else:
        why_none = "no trade held money" if placed else "there are no trades"
        sentences.append(f"{RANDOM_DATES}not computed, because {why_none}.")
    finite = {key: value for key, value in found.items() if math.isfinite(value)}
    if len(finite) < len(found):
        undefined = ", ".join(key for key in found if key not in finite)
        sentences.append(f"Not defined for this run, so left out: {undefined}.")
    shared = "" if plain is df else f" {PRICES_ONLY}"
    return finite, sentences + _words(finite, left_out + shared)
