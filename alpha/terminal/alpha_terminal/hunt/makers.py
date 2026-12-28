"""Where the ideas of a hunt come from, and the groups of markets it hunts in.

A maker gets the ground and `Store.search_view()`, which holds nothing from a second look, and gives
back ideas. It never tests them. `MAKERS` is the whole list, so a new source is one line there.

The coin tosses are the check of the machine: slow random rankings and moments without any sense. If
clearly more than 5 of 100 look better than 1 in 20 luck, the machine is wrong and not the market.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from alpha_terminal.hunt import formulas, leaders, shapes
from alpha_terminal.hunt.published import FAMILY as PUBLISHED_FAMILY
from alpha_terminal.hunt.published import PUBLISHED, library_ideas
from alpha_terminal.hunt.reading import HOLDS, LOW_COST
from alpha_terminal.hunt.signals import FAMILIES as SIGNAL_FAMILIES
from alpha_terminal.hunt.signals import NONE, SIDES, SIGNALS, begins, other_side_of
from alpha_terminal.hunt.store import Idea
from alpha_terminal.hunt.switches import ALWAYS, SWITCHES, usable
from alpha_terminal.research import bars_store

TOSSES = 100
TOSS, TOSS_FAMILY = "coin tosses", "coin toss"
_TOSS_START = pd.Timestamp("2000-01-01")
_KEEPS = 0.97  # of yesterday's value: slow, like the signals a swing trader can follow
_MATCH_FROM = 1.8
# Every kind of idea, in the order of the map.
FAMILIES = (
    *SIGNAL_FAMILIES,
    PUBLISHED_FAMILY,
    *formulas.FAMILIES,
    shapes.FAMILY,
    leaders.FAMILY,
)
# What no maker makes yet: said when all ideas are searched, and shown as empty rows of the map.
NOT_YET = ("numbers from outside the price",)
MORE = " and ".join(NOT_YET)


@dataclass(frozen=True)
class Ground:
    """A group of markets, how it is split, and what its ideas are read against."""

    name: str
    asset_class: str
    split_markets: bool
    cost: float = LOW_COST  # percent a side
    against: dict[str, str] = field(default_factory=lambda: {"rank": "day", "when": "day"})
    library: tuple[str, ...] = ("us-equities", "multi")  # the markets of the records that fit

    @property
    def market(self) -> str:
        """The key of the run ledger that the panel tests on this group use too."""
        return f"PANEL:{self.asset_class}|1d"

    @property
    def split(self) -> str:
        return (
            "split by years and by halves of the markets"
            if self.split_markets
            else ("split by years only")
        )

    def load(self) -> object:
        return bars_store.load_panel(asset_class=self.asset_class)

    def symbols(self) -> list[str]:
        """The markets `load` gives, from the index alone."""
        return [
            row["symbol"]
            for row in bars_store.index()
            if row.get("asset_class") == self.asset_class
            and row.get("rows", 0) >= bars_store.MIN_DAYS
        ]


GROUNDS = {
    "stocks": Ground("stocks", "stock", split_markets=True),
    # The rule for halves would put all bond funds in one of them, so a bond idea could never be
    # looked at twice. With so few markets a moment is read against their average.
    "funds": Ground(
        "funds",
        "etf",
        split_markets=False,
        against={"rank": "day", "when": "average"},
        library=("multi", "futures"),
    ),
}


def _signal_name(name: str, side: str, kind: str, hold: int, switch: str) -> str:
    more = f", {SWITCHES[switch]}" if switch != ALWAYS else ""
    if kind == "rank":
        return f"{name}, {side}est third, {hold} days{more}"
    place = "top" if side == "high" else "lowest"
    return f"{name} enters its own {place} tenth of a year, {hold} days{more}"


def signal_ideas(ground: Ground, view: pd.DataFrame) -> Iterator[Idea]:
    # The ideas without a switch come first: a hunt with a last day has read those at least.
    for switch in (ALWAYS, *usable()[0]):
        # Without a switch the body stays as it was before there were any, and so does the key.
        more = f"|{switch}" if switch != ALWAYS else ""
        for name, signal in SIGNALS.items():
            for kind in ("rank", "when"):
                for side, hold in product(SIDES, HOLDS):
                    yield Idea(
                        name=_signal_name(name, side, kind, hold, switch),
                        kind=kind,
                        body=f"{name}|{side}{more}",
                        ground=ground.name,
                        family=signal.family,
                        hold=hold,
                        against=ground.against[kind],
                        cost=ground.cost,
                        why=signal.why,
                        other_side=other_side_of(name, signal, side),
                        maker="signals",
                    )


def coin_tosses(ground: Ground, view: pd.DataFrame) -> Iterator[Idea]:
    for number in range(TOSSES):
        kind, hold = ("rank", "when")[number % 2], HOLDS[number // 2 % len(HOLDS)]
        yield Idea(
            name=f"coin toss {number + 1}, {hold} days",
            kind=kind,
            body=f"seed {number}",
            ground=ground.name,
            family=TOSS_FAMILY,
            hold=hold,
            against=ground.against[kind],
            cost=ground.cost,
            why="A coin toss, to check the machine.",
            other_side=NONE,
            maker=TOSS,
        )


MAKERS: dict[str, Callable[[Ground, pd.DataFrame], Iterator[Idea]]] = {
    "signals": signal_ideas,
    PUBLISHED: library_ideas,
    formulas.MAKER: formulas.formula_ideas,
    shapes.MAKER: shapes.shape_ideas,
    leaders.MAKER: leaders.leader_ideas,
    TOSS: coin_tosses,
}
# Makers that ask the lab or read all bars; they are not called when nobody asked for their ideas.
_SLOW = {
    formulas.MAKER: formulas.FAMILIES,
    shapes.MAKER: (shapes.FAMILY,),
    leaders.MAKER: (leaders.FAMILY,),
}


def _asked_for(maker: str, families: tuple[str, ...] | None) -> bool:
    return families is None or maker not in _SLOW or bool(set(_SLOW[maker]) & set(families))


def left_out(ground: Ground, families: tuple[str, ...] | None) -> str:
    """What is missing before all formulas can be made here, or nothing."""
    if formulas.MAKER not in MAKERS or not _asked_for(formulas.MAKER, families):
        return ""
    return formulas.said(len(ground.symbols()))


def make_ideas(
    ground: Ground, view: pd.DataFrame, families: tuple[str, ...] | None = None
) -> list[Idea]:
    """All ideas of all makers. The coin tosses come along whatever families are asked for."""
    return [
        idea
        for maker, make in MAKERS.items()
        if _asked_for(maker, families)
        for idea in make(ground, view)
        if families is None or idea.family in (*families, TOSS_FAMILY)
    ]


def toss_table(idea: object, close: pd.DataFrame) -> pd.DataFrame:
    """The random table of a coin toss, the same on a day whatever days and markets are asked for.

    Each market draws from its own seed, one number a calendar day since 2000.
    """
    seed = int(idea.body.removeprefix("seed "))
    days = (close.index - _TOSS_START).days.to_numpy()
    table = np.empty((len(days), close.shape[1]))
    for place, symbol in enumerate(close.columns):
        rng = np.random.default_rng([seed, zlib.crc32(str(symbol).encode())])
        steps = rng.standard_normal(int(days[-1]) + 1) * np.sqrt(1 - _KEEPS**2)
        table[:, place] = lfilter([1.0], [1.0, -_KEEPS], steps)[days]
    values = pd.DataFrame(table, index=close.index, columns=close.columns).where(close > 0)
    return values if idea.kind == "rank" else begins(values > _MATCH_FROM, values.notna())
