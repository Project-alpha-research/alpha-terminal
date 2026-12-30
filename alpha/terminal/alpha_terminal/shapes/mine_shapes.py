"""`mine_shapes(group)`: shapes that repeat in the bars library, and what followed them.

Why it is built this way: the owner asks for shapes that repeat, and any search finds some. So the
groups are made on the training years alone (`mined.py`), every group is shown, and what followed is
read apart on years the groups have not seen. Each group is a chance to find something by luck, so
the one ledger row counts each group as a try.

No look-ahead: the first unseen day is fixed before anything is read, and no centre moves after it.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.engine.clean import group_contracts
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import by_kind, largest_faults
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.research.coins import load_coin
from alpha_terminal.research.crypto_wide import wide_panel
from alpha_terminal.research.reading import ResearchError, record, whole
from alpha_terminal.setup_lab.many import markets_of
from alpha_terminal.setup_lab.many_report import WIDE
from alpha_terminal.setup_lab.scan import EMPTY, library_look_key
from alpha_terminal.shapes.mine_report import answer_data, render, write_page
from alpha_terminal.shapes.mined import Mined, mine
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import Reading, day

KIND = "mine_shapes"
POINTS = 5
UNSEEN_SHARE = 1 / 3
Library = dict[str, pd.DataFrame]


def mine_shapes(
    group: str = "all",
    *,
    window: int = 24,
    horizon: int = 10,
    unseen_from: str | None = None,
    commission_pct: float | None = None,
    seed: int = 7,
    as_page: bool = False,
    api: TerminalApi | None = None,
) -> Reading:
    """Group the price stretches of `group` by shape and read what followed each group.

    `group` is that of `setup_many` ("all", "stocks", "ETFs", "coins"), or "crypto-wide" for the
    table with the coins that left. `unseen_from` is the first day the groups are made without;
    left out, the last third of the time. `as_page` also draws each group on a Notebook page.

    Example prompt: "Search all crypto for shapes that repeat, and test them honestly."
    """
    window = whole(window, "window", 10, 120)
    horizon, seed = whole(horizon, "horizon", 1, 60), whole(seed, "seed", 0)
    name, library, unread = _library(group)
    if not library:
        return Reading(EMPTY, {"group": name, "markets": 0, "rows": []})
    _enough(library, 2 * window + horizon)
    split = _split(library, unseen_from)
    with call(KIND) as state:
        cost, source = cost_pct({"commission_pct": commission_pct})
    try:
        found = mine(
            library,
            window=window,
            points=POINTS,
            horizon=horizon,
            cost=2 * cost / 100,
            split=split,
            seed=seed,
        )
    except ValueError:
        raise ResearchError(
            f"The days before {day(split)} hold too few different shapes to make groups. Choose a "
            "later unseen_from, a shorter window or a larger group."
        ) from None
    found.left_out.update(unread)
    settings = {
        "group": name,
        "window": window,
        "points": POINTS,
        "horizon": horizon,
        "unseen_from": day(split),
        "commission_pct": cost,
        "seed": seed,
    }
    facts = {**settings, **_bars_facts(library), "commission_from": source, "wide": name == WIDE}
    read = {symbol: bars for symbol, bars in library.items() if symbol not in found.left_out}
    contracts = group_contracts(name, read)
    facts |= {
        "notes": [*state.notes, *([contracts] if contracts else [])],
        "faults": by_kind({symbol: largest_faults(bars, ()) for symbol, bars in read.items()}),
        "page": "",
    }
    # Without a day of the caller the split moves with the bars, and the question stays the same.
    asked = settings | {"unseen_from": None if unseen_from is None else day(split)}
    data = _recorded(found, library, settings, facts, settings_key(KIND, **asked))
    if as_page:
        data["page"] = write_page(api, data)
    return Reading(render(data), data)


def _recorded(found: Mined, library: Library, settings: dict, facts: dict, same: str) -> dict:
    """The answer's data, after the one ledger row that counts each group as a try."""
    looks = [[s, int(bars["ts"].iloc[-1]), len(bars)] for s, bars in sorted(library.items())]
    key = library_look_key(KIND, sorted(settings.items()), looks)
    cost = settings["commission_pct"]
    said = record(
        KIND,
        "library",
        {name: facts[name] for name in ("bars_from", "bars_to", "bar_count")},
        settings,
        key,
        variants=len(found.rows),
        costs={"on": cost > 0, "pct": cost, "from": facts["commission_from"]},
        labels=[] if cost > 0 else ["costs-off"],
        settings_key=same,
    )
    return answer_data(found, {**facts, "look_key": key, "recorded": said})


# --- the bars ---


def _library(group: str) -> tuple[str, Library, dict[str, str]]:
    """The group's name, its bars by symbol, and why a market could not be read."""
    if str(group).strip().lower() == WIDE:
        panel = wide_panel()
        return WIDE, {coin: load_coin(coin, panel) for coin in panel.coins}, {}
    name, held = markets_of(group, WIDE)
    library, unread = {}, {}
    for row in held:
        try:
            library[row["symbol"]] = stored_bars(row["symbol"])
        except BarsStoreError as error:
            unread[row["symbol"]] = str(error)
    return name, library, unread


def _bars_facts(library: Library) -> dict[str, int]:
    return {
        "bars_from": min(int(bars["ts"].iloc[0]) for bars in library.values()),
        "bars_to": max(int(bars["ts"].iloc[-1]) for bars in library.values()),
        "bar_count": sum(len(bars) for bars in library.values()),
    }


def _enough(library: Library, needed: int) -> None:
    longest = max(map(len, library.values()))
    if longest < needed:
        raise ResearchError(
            f"This search needs at least {needed} daily bars of a market; the longest history here "
            f"has {longest}. Ask for a shorter window or horizon."
        )


def _split(library: Library, unseen_from: str | None) -> int:
    """The first second of the unseen part: the day asked for, or the last third of the time."""
    facts = _bars_facts(library)
    if unseen_from is None:
        first = float(pd.Series([int(bars["ts"].iloc[0]) for bars in library.values()]).median())
        last = facts["bars_to"]
        return int(
            pd.Timestamp(last - (last - first) * UNSEEN_SHARE, unit="s").floor("D").timestamp()
        )
    try:
        asked = int(pd.Timestamp(unseen_from).timestamp())
    except (TypeError, ValueError):
        raise ResearchError(
            f"unseen_from must be a day such as 2023-08-01, not {unseen_from!r}."
        ) from None
    if not facts["bars_from"] < asked <= facts["bars_to"]:
        raise ResearchError(
            f"unseen_from must lie between {day(facts['bars_from'])} and {day(facts['bars_to'])}, "
            f"the first and the last bar of these markets, not {day(asked)}."
        )
    return asked
