"""The paper days of an idea of the hunt: what it did on days that came after it was picked.

A pick writes the first line of a follow (`alpha_terminal.follow`), and that line fixes everything:
the idea with its code, the hold, the commission, the markets and the start day. The journal, its
chain and its `changed` lines are those of the follow; only the reading of a day is made here,
because an idea of the hunt holds many markets and the follow reruns a script on one.

A new day is its own run, so a day that is filled in later never sees later bars. What the idea
wants is made from the bars before that day, as an order for its open would have been; a rule that
needs the day itself then names other markets than it does later, and the journal says so. The
return of a day is the gain from the open of the day before to the open of the day, after
costs and beside the group. So the first paper day begins at the open of the start day itself.

A paper day is no new try: the idea was chosen before the day came, so the run ledger gets no row.
"""

from __future__ import annotations

import uuid
from collections.abc import Container, Mapping
from dataclasses import asdict
from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple

import numpy as np
import pandas as pd

from alpha_terminal.hunt.makers import GROUNDS
from alpha_terminal.hunt.reading import prices, read, shares
from alpha_terminal.hunt.signals import Scores, code_of
from alpha_terminal.hunt.store import Idea
from alpha_terminal.hunt.tried import money_of
from alpha_terminal.journal import JournalError

KIND = "hunt"


class PaperError(RuntimeError):
    """The paper days cannot be read; the message says what to do."""


class PaperDay(NamedTuple):
    names: tuple[str, ...]  # held after the close of the day
    ret: float


class _Whole(NamedTuple):
    """One run over all days of a panel; row t of `gain` is known at the open of day t+2."""

    gain: pd.Series
    group: pd.Series
    held: pd.DataFrame
    money: pd.DataFrame


def _run(idea: Idea, panel: object, known: object = None) -> _Whole:
    """The idea booked on `panel`; what it wants is made from `known`, the bars it could see."""
    money = money_of(idea, Scores(panel if known is None else known))
    money = money.reindex(panel.close.index).fillna(0.0)  # the last day decides nothing yet
    found = read(money, panel.open, panel.close, idea.hold, idea.cost, idea.against)
    return _Whole(found.net, found.beside, shares(money, panel.open, idea.hold), money)


def group_of(idea: Idea, panel: object) -> pd.Series:
    """What the group earned beside the idea, by day."""
    return _run(idea, panel).group


def slope_on_group(idea: Idea, panel: object) -> float:
    """How much of the group's own moves a timing idea carries, over all days so far."""
    if idea.against == "day":
        return 0.0
    run = _run(idea, panel)
    went_in = (run.money.sum(axis=1) > 0).reindex(run.gain.index)
    gain, group = (series.loc[went_in.idxmax() :] for series in (run.gain, run.group))
    return float(np.polyfit(group, gain, 1)[0]) if went_in.any() and group.std() > 0 else 0.0


def plan_of(
    idea: Idea, number: int, name: str, panel: object, slope: float, second_look: str | None
) -> dict:
    """The first line of the follow. `second_look` names the stored series of the second look."""
    return {
        "type": "start",
        "follow": uuid.uuid4().hex[:8],
        "idea": f"hunt-{number}",
        "name": name,
        "run": None,
        "kind": KIND,
        "symbol": idea.ground,
        "asset_class": GROUNDS[idea.ground].asset_class,
        "script": code_of(idea),
        "hold": idea.hold,
        "options": {"commission_pct": idea.cost},
        "start": f"{panel.close.index[-1]:%Y-%m-%d}",
        "bars_sha256": None,
        "result_sha256": second_look,
        "number": int(number),
        "of_hunt": asdict(idea),
        "markets": [str(market) for market in panel.close.columns],
        "slope": slope,
    }


def less_group(plan: Mapping) -> str:
    """What `_of` takes off each day of a timing idea, in words; nothing for any other idea."""
    if plan["of_hunt"]["against"] != "average":
        return ""
    # From its digits: as a float 0.145 lies under its own half and would be shown as 0.14.
    slope = Decimal(str(plan["slope"])).quantize(Decimal("0.01"), ROUND_HALF_UP) + 0
    return f"less {slope} times what"


def _of(plan: Mapping, run: _Whole) -> dict[str, PaperDay]:
    """Each day after the start that the run holds."""
    days, found = run.held.index, {}
    for at in range(2, len(days)):
        day = f"{days[at]:%Y-%m-%d}"
        if day > plan["start"]:
            gain = float(run.gain.iloc[at - 2]) - plan["slope"] * float(run.group.iloc[at - 2])
            row = run.held.iloc[at - 1]
            found[day] = PaperDay(tuple(str(name) for name in row.index[row > 0]), gain)
    return found


def read_days(
    plan: Mapping, written: Container[str]
) -> tuple[dict[str, PaperDay], dict[str, PaperDay]]:
    """The days not written yet, each as it stood on that day, and all days as they read now."""
    from alpha_terminal.research.panel_test import part_of

    idea = Idea(**plan["of_hunt"])
    panel = GROUNDS[plan["symbol"]].load()
    markets = [name for name in plan["markets"] if name in panel.close.columns]
    if not markets:
        raise PaperError(f"The bars library holds none of the {plan['symbol']} of this idea.")
    panel = part_of(panel, slice(None), markets)
    latest, fresh = _of(plan, _run(idea, panel)), {}
    for day in latest:
        if day not in written:
            upto = part_of(panel, slice(None, day))
            before = part_of(upto, upto.close.index[:-1])
            fresh[day] = _of(plan, _run(idea, upto, before))[day]
    return fresh, latest


def names_now(idea: Idea, panel: object) -> tuple[pd.Series, pd.Series]:
    """What the idea buys at the next open and what it holds now, as parts of the account."""
    run = _run(idea, panel)
    buys = run.money.iloc[-1]
    worth = prices(panel.open, panel.close).iloc[-1]
    held = run.held.iloc[-2] * panel.close.iloc[-1].fillna(worth)
    return tuple(
        part[part > 0].sort_values(ascending=False, kind="stable") for part in (buys, held)
    )


def followed_now(rows: list[dict] | None = None) -> dict[str, dict]:
    """The first line of each follow of the hunt that has not ended, by the key of its idea.

    Not by its number: a store that had to start empty counts from 1 again, and the journal stays.
    `rows` are those of the journal, for a caller that has them already.
    """
    from alpha_terminal.follow.book import active, journal

    found = active(journal().read()[0] if rows is None else rows)
    return {Idea(**row["of_hunt"]).key: dict(row) for row in found if row.get("kind") == KIND}


def followed_keys() -> tuple[set[str] | None, str]:
    """The keys of the ideas followed now, or None and a sentence when the journal is no help."""
    try:
        return set(followed_now()), ""
    except JournalError as error:
        return None, f"Which ideas are followed is not known now. {error}"
