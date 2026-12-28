"""The signals of the edge hunt: what each one measures, why it may work, who leaves it.

12 signals are made on every ground. Four more, of the family "coin trades", are made only where the
files say who traded: the share of impatient buying over 5 and over 20 days, the size of a trade and
the number of trades, the last two against their own 60-day mean.

Each is a ratio, or money traded, never a price level: our prices know later splits, so a
level would tell a test about days to come. A signal is read as a ranking ("rank": the markets with
the highest or the lowest value) and as a moment ("when": the first day a market stands in the top
or the lowest tenth of its own past year). A value at day t uses bars up to the close of t only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from alpha_terminal.hunt.switches import ALWAYS, on_days

SIDES = ("high", "low")
TOO_SMALL, TOO_DULL, TOO_FRIGHTENING, FORCED, NONE = OTHER_SIDES = (
    "too small for funds",
    "too slow or dull",
    "too frightening at that moment",
    "a forced seller",
    "none of these",
)
YEAR, HALF_YEAR = 252, 126
OWN_PLACE = 0.9  # "in its own top tenth of a year"


@dataclass(frozen=True)
class Signal:
    family: str
    make: Callable[[object], pd.DataFrame]
    why: str
    other_side: str
    needs: tuple[str, ...] = ()  # every frame it reads that only some grounds have


def _moves(p: object) -> pd.DataFrame:
    return p.close.pct_change(fill_method=None)


def _traded(p: object) -> pd.DataFrame:
    return p.close * p.volume


def _log_traded(p: object) -> pd.DataFrame:
    money = _traded(p)
    return np.log(money.where(money > 0))


SIGNALS: dict[str, Signal] = {
    "12-month momentum": Signal(
        "trend",
        lambda p: p.close.shift(21) / p.close.shift(YEAR) - 1,
        "News is priced in slowly, so what rose goes on; what fell for a year can jump back.",
        TOO_DULL,
    ),
    "half-year move": Signal(
        "trend",
        lambda p: p.close / p.close.shift(HALF_YEAR) - 1,
        "Buyers follow a rise for months; after a long fall the last sellers give up.",
        TOO_DULL,
    ),
    "distance from the year's high": Signal(
        "trend",
        lambda p: p.close / p.close.rolling(YEAR).max() - 1,
        "Near an old high people sell too early; far below it nobody dares to buy.",
        TOO_FRIGHTENING,
    ),
    "last month": Signal(
        "falls",
        lambda p: p.close / p.close.shift(21) - 1,
        "Who must sell at once pays for it, so a fall comes back; a rise on real news goes on.",
        FORCED,
    ),
    "two-year move": Signal(
        "falls",
        lambda p: p.close / p.close.shift(2 * YEAR) - 1,
        "Hopes and fears that grew for two years go too far, up as well as down, and turn slowly.",
        TOO_DULL,
    ),
    "distance from the year's low": Signal(
        "falls",
        lambda p: p.close / p.close.rolling(YEAR).min() - 1,
        "Near its low a market is sold for tax and for looks; far above it buyers follow the rise.",
        TOO_FRIGHTENING,
    ),
    "worst day of the month": Signal(
        "falls",
        lambda p: _moves(p).rolling(21).min(),
        "After a shock holders and funds must sell; a month without one keeps buyers calm.",
        FORCED,
    ),
    "60-day swings": Signal(
        "calm",
        lambda p: _moves(p).rolling(60).std(),
        "Many pay too much for wild markets that can double, so calm ones stay cheap.",
        TOO_DULL,
    ),
    "largest day of the month": Signal(
        "calm",
        lambda p: _moves(p).rolling(21).max(),
        "A jump draws buyers who want a lottery ticket; a market without one is overlooked.",
        NONE,
    ),
    "daily range": Signal(
        "calm",
        lambda p: ((p.high - p.low) / p.close).rolling(20).mean(),
        "Wide days pay those who dare to hold through them; narrow days bore the buyers away.",
        TOO_FRIGHTENING,
    ),
    "money traded": Signal(
        "volume",
        lambda p: _log_traded(p).rolling(20).mean(),
        "What trades little must pay for the trouble of selling it; what trades much is in favour.",
        TOO_SMALL,
    ),
    "money traded against its year": Signal(
        "volume",
        lambda p: _traded(p).rolling(20).mean() / _traded(p).rolling(250).mean(),
        "New attention brings buyers for weeks; a forgotten market has few sellers left.",
        TOO_SMALL,
    ),
}
FAMILIES = tuple(dict.fromkeys(signal.family for signal in SIGNALS.values()))
# The end of a signal that its `other_side` speaks of, where it is not true of both ends: who must
# sell is found among the worst falls, and only what trades little is too small for a fund.
_ONE_END = {
    "distance from the year's high": "low",
    "last month": "low",
    "distance from the year's low": "low",
    "worst day of the month": "low",
    "60-day swings": "low",
    "daily range": "high",
    "money traded": "low",
    "money traded against its year": "low",
}


def other_side_of(name: str, signal: Signal, side: str) -> str:
    """Why nobody takes this end of the signal."""
    return signal.other_side if _ONE_END.get(name, side) == side else NONE


def _impatient(days: int) -> Callable[[object], pd.DataFrame]:
    return lambda p: (p.taker_buy_quote_volume / p.quote_volume).rolling(days).mean()


def _against_its_mean(table: pd.DataFrame) -> pd.DataFrame:
    return table / table.rolling(60).mean()


COIN_FAMILY = "coin trades"
# Made only on a ground that has all their frames. The files of the coins say who was impatient.
COIN_SIGNALS: dict[str, Signal] = {
    "impatient buying, 5 days": Signal(
        COIN_FAMILY,
        _impatient(5),
        "Who buys at once at any price may know something; who sells so may have no choice.",
        NONE,
        needs=("taker_buy_quote_volume", "quote_volume"),
    ),
    "impatient buying, 20 days": Signal(
        COIN_FAMILY,
        _impatient(20),
        "A large buyer splits his order over weeks, so his haste lasts; a crowd tires.",
        NONE,
        needs=("taker_buy_quote_volume", "quote_volume"),
    ),
    "size of a trade": Signal(
        COIN_FAMILY,
        lambda p: _against_its_mean(p.quote_volume / p.trade_count),
        "Larger trades than usual are those of larger buyers; small ones are those of the crowd.",
        TOO_SMALL,
        needs=("quote_volume", "trade_count"),
    ),
    "number of trades": Signal(
        COIN_FAMILY,
        lambda p: _against_its_mean(p.trade_count),
        "A crowd that arrives moves the price for days; one that has left can come back.",
        NONE,
        needs=("trade_count",),
    ),
}
ALL_SIGNALS = SIGNALS | COIN_SIGNALS
# The words of the map for a frame that is not there.
NEEDS = {
    "taker_buy_quote_volume": "impatient buying",
    "quote_volume": "dollars traded",
    "trade_count": "number of trades",
}
# What every second look is set against, by the words used for it.
KNOWN = {
    "12-month momentum": "12-month momentum",
    "one-month move": "last month",
    "60-day swings": "60-day swings",
    "money traded": "money traded",
}


def begins(inside: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """The first day of each run. A day that is not known neither ends a run nor starts one."""
    before = inside.astype(float).where(known).ffill().shift(1)
    return inside & known & before.eq(0.0)


class Scores:
    """The signals of one panel, each worked out once: a hunt asks for each of them 12 times."""

    def __init__(self, panel: object) -> None:
        self.panel = panel
        self.kept: dict[str, object] = {}  # what the other makers work out once for this panel
        self._raw: dict[str, pd.DataFrame] = {}
        self._place: dict[str, pd.DataFrame] = {}
        self._on: dict[str, pd.Series] = {}

    def raw(self, name: str) -> pd.DataFrame:
        if name not in self._raw:
            signal = ALL_SIGNALS[name]
            lost = [NEEDS[f] for f in signal.needs if getattr(self.panel, f, None) is None]
            if lost:
                raise ValueError(f"The files have no {', no '.join(lost)}, so {name} is empty.")
            made = signal.make(self.panel)
            self._raw[name] = made.replace([np.inf, -np.inf], np.nan)
        return self._raw[name]

    def _own_place(self, name: str) -> pd.DataFrame:
        if name not in self._place:
            window = self.raw(name).rolling(YEAR, min_periods=HALF_YEAR)
            self._place[name] = window.rank(pct=True)
        return self._place[name]

    def _on_days(self, switch: str) -> pd.Series:
        if switch not in self._on:
            self._on[switch] = on_days(switch, self.panel.close)
        return self._on[switch]

    def score(self, name: str, side: str, kind: str, switch: str = ALWAYS) -> pd.DataFrame:
        """With a switch, a day on which it is off has no value and no match: no money goes in."""
        table = self._whole(name, side, kind)
        if switch == ALWAYS:
            return table
        table = table.copy()  # the kept one serves the other switches too
        table.loc[~self._on_days(switch)] = np.nan if kind == "rank" else False
        return table

    def _whole(self, name: str, side: str, kind: str) -> pd.DataFrame:
        if name not in ALL_SIGNALS or side not in SIDES or kind not in ("rank", "when"):
            raise ValueError(f"No signal {name}, {side}, {kind}.")
        if kind == "rank":
            return self.raw(name) if side == "high" else -self.raw(name)
        place = self._own_place(name)
        if side == "low":
            # The place of the lowest: the same as the place among the negative values.
            count = self.raw(name).rolling(YEAR, min_periods=HALF_YEAR).count()
            place = 1 - place + 1 / count
        return begins(place > OWN_PLACE, place.notna())


def score(panel: object, name: str, side: str, kind: str, switch: str = ALWAYS) -> pd.DataFrame:
    """The table of one idea: a value (`rank`), or True on the day a match begins (`when`)."""
    return Scores(panel).score(name, side, kind, switch)


def one_market(df: pd.DataFrame) -> SimpleNamespace:
    """The bars of one market as a panel with one column, for a rule that reads one market."""
    names = ("open", "high", "low", "close", "volume")
    return SimpleNamespace(**{name: df[[name]].set_axis(["it"], axis=1) for name in names})


def code_of(idea: object) -> str:
    """The idea as a script: `factor(p)` for `panel_test`, or `rule(df)` for `setup_lab`."""
    if "\n" in idea.body:  # an idea with code of its own: its first line names the record
        return idea.body.partition("\n")[2]
    name, side, *switch = idea.body.split("|")
    more = f', "{switch[0]}"' if switch else ""
    if idea.kind == "rank":
        return (
            "from alpha_terminal.hunt.signals import score\n\n\n"
            "def factor(p):\n"
            f'    return score(p, "{name}", "{side}", "rank"{more})\n'
        )
    alone = "# On one market alone, the group of the switch is this market.\n" if more else ""
    return (
        "from alpha_terminal.hunt.signals import one_market, score\n\n\n"
        + alone
        + "def rule(df):\n"
        f'    return score(one_market(df), "{name}", "{side}", "when"{more})["it"].to_numpy()\n'
    )
