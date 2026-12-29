"""Where the ideas of a hunt come from.

A maker gets the ground and `Store.search_view()`, which holds nothing from a second look, and gives
back ideas. It never tests them. `MAKERS` is the whole list, so a new source is one line there.

The coin tosses are the check of the machine: slow random rankings and moments without any sense. If
clearly more than 5 of 100 look better than 1 in 20 luck, the machine is wrong and not the market.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator
from itertools import product

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from alpha_terminal.hunt import bred, formulas, leaders, outside, shapes
from alpha_terminal.hunt.grounds import GROUNDS as GROUNDS  # read from here by callers
from alpha_terminal.hunt.grounds import Ground
from alpha_terminal.hunt.published import FAMILY as PUBLISHED_FAMILY
from alpha_terminal.hunt.published import PUBLISHED, WRITTEN_FAMILY, library_ideas
from alpha_terminal.hunt.reading import HOLDS
from alpha_terminal.hunt.signals import (
    COIN_FAMILY,
    COIN_SIGNALS,
    NONE,
    SIDES,
    SIGNALS,
    Signal,
    begins,
    other_side_of,
)
from alpha_terminal.hunt.signals import FAMILIES as SIGNAL_FAMILIES
from alpha_terminal.hunt.store import Idea
from alpha_terminal.hunt.switches import ALWAYS, SWITCHES, usable, years_words

SIGNAL_MAKER, OUTSIDE_MAKER = "signals", "outside numbers"
TOSSES = 100
TOSS, TOSS_FAMILY = "coin tosses", "coin toss"
_TOSS_START = pd.Timestamp("2000-01-01")
_KEEPS = 0.97  # of yesterday's value: slow, like the signals a swing trader can follow
_MATCH_FROM = 1.8
# Every kind of idea, in the order of the map.
FAMILIES = (
    *SIGNAL_FAMILIES,
    COIN_FAMILY,
    *outside.FAMILIES,
    PUBLISHED_FAMILY,
    WRITTEN_FAMILY,
    *formulas.FAMILIES,
    shapes.FAMILY,
    leaders.FAMILY,
    bred.FAMILY,
)
# The sources that still grow, without a new maker: said when all ideas are searched.
MORE = (
    "new published ideas in the library, and formulas that the machine breeds when you say "
    '"Let the machine breed new formulas for stocks tonight"'
)


def _signal_name(name: str, side: str, kind: str, hold: int, words: str = "") -> str:
    more = f", {words}" if words else ""
    if kind == "rank":
        return f"{name}, {side}est third, {hold} days{more}"
    place = "top" if side == "high" else "lowest"
    return f"{name} enters its own {place} tenth of a year, {hold} days{more}"


def _from_signal(
    ground: Ground, name: str, signal: Signal, how: tuple[str, str, int], **more: str
) -> Idea:
    """One way to read one signal: `how` is the kind, the side and the days it is held."""
    kind, side, hold = how
    switch = more.get("switch", ALWAYS)
    return Idea(
        name=_signal_name(name, side, kind, hold, more.get("words", "")),
        kind=kind,
        # Without a switch the body stays as it was before there were any, and so does the key.
        body=f"{name}|{side}" + (f"|{switch}" if switch != ALWAYS else ""),
        ground=ground.name,
        family=more.get("family", signal.family),
        hold=hold,
        against=ground.against[kind],
        cost=ground.cost,
        why=" ".join(filter(None, [signal.why, more.get("why")])),
        other_side=other_side_of(name, signal, side),
        maker=more.get("maker", SIGNAL_MAKER),
    )


def signal_ideas(ground: Ground, view: pd.DataFrame) -> Iterator[Idea]:
    # The ideas without a switch come first: a hunt with a last day has read those at least.
    days = ground.days()
    for switch in (ALWAYS, *usable()[0]):
        more = {"switch": switch, "words": SWITCHES.get(switch, "")}
        more["why"] = years_words(switch, days)
        for name, signal in SIGNALS.items():
            for how in product(("rank", "when"), SIDES, HOLDS):
                yield _from_signal(ground, name, signal, how, **more)


def coin_trade_ideas(ground: Ground, view: pd.DataFrame) -> Iterator[Idea]:
    """Who bought and how, where the files say it: today only those of the coins."""
    frames = ground.frames()
    for name, signal in COIN_SIGNALS.items():
        if set(signal.needs) <= set(frames):
            for how in product(("rank", "when"), SIDES, HOLDS):
                yield _from_signal(ground, name, signal, how, maker="coin trades")


def outside_ideas(ground: Ground, view: pd.DataFrame) -> Iterator[Idea]:
    """The 12 signals on the days of an outside number, held 20 days, and what its days allow."""
    days = ground.days()
    for switch, words, family, reason in outside.switches(ground.coins):
        why = " ".join(filter(None, [reason, outside.years_words(family, days)]))
        more = {"switch": switch, "words": words, "family": family, "why": why}
        for name, signal in SIGNALS.items():
            for kind, side in product(("rank", "when"), SIDES):
                how = (kind, side, outside.HOLD)
                yield _from_signal(ground, name, signal, how, maker=OUTSIDE_MAKER, **more)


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
    SIGNAL_MAKER: signal_ideas,
    "coin trades": coin_trade_ideas,
    OUTSIDE_MAKER: outside_ideas,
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
    """What is missing before all formulas can be made here, and what a formula search does."""
    markets = len(ground.symbols())
    said = [bred.start_words(markets)] if bred.asked(families) else []
    if formulas.MAKER in MAKERS and _asked_for(formulas.MAKER, families):
        said.append(formulas.said(markets))
    return " ".join(filter(None, said))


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
