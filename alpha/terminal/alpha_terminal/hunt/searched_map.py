"""The map of what the hunt searched: kinds of idea down, grounds across, and what is missing.

Why a module of its own: the page only draws the map, and the words of a cell come from what each
ground holds on this computer, which is work of another kind.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.hunt import bred, formulas, leaders, outside
from alpha_terminal.hunt.makers import FAMILIES, GROUNDS, TOSS, Ground
from alpha_terminal.hunt.reading import MIN_MARKETS
from alpha_terminal.hunt.signals import COIN_FAMILY, NEEDS
from alpha_terminal.research.bars_store import BarsStoreError

NOBODY = "nobody has looked"


def map_words() -> tuple[str, ...]:
    """What the names in the map mean that say too little by themselves."""
    return (
        "Small: stocks of small companies.",
        f"Published 2015: {formulas.count_2015()}formulas from one paper of that year.",
        "Formula search: formulas that the machine made itself.",
    )


def the_map(ideas: pd.DataFrame) -> pd.DataFrame:
    """Kinds of idea down, grounds across: the tries and the last day read, or what is missing."""
    rows, grounds = list(FAMILIES), list(GROUNDS)
    done = ideas[(ideas["maker"] != TOSS) & ideas["search_days"].notna()]
    last = done["look_last"].fillna(done["search_last"]).astype(str)
    count = pd.crosstab(done["family"], done["ground"]).reindex(
        index=rows, columns=grounds, fill_value=0
    )
    newest = pd.crosstab(done["family"], done["ground"], values=last, aggfunc="max").reindex(
        index=rows, columns=grounds
    )
    empty = {name: _no_data(name) for name in grounds}
    cells = {}
    for name in grounds:
        # Worked out once for a ground: for coins each of them reads a file.
        more = {} if empty[name] else _what_is_there(GROUNDS[name])
        cells[name] = [
            _cell(int(count.loc[row, name]), newest.loc[row, name], empty[name], more.get(row, ""))
            for row in rows
        ]
    return pd.DataFrame(cells, index=rows)


def _what_is_there(ground: Ground) -> dict[str, str]:
    """What the map adds for the kinds of idea that need more than the prices and the volume."""
    days, there = ground.days(), ground.frames()
    lost = [words for frame, words in NEEDS.items() if frame not in there]
    trades = f"no data yet: {', '.join(lost)}" if lost else ""
    more = {family: outside.cell(family, ground.coins, days) for family in outside.FAMILIES}
    lab = (*formulas.FAMILIES, bred.FAMILY)
    more |= dict.fromkeys(lab, formulas.needs(len(ground.symbols())))
    leads = leaders.needs(ground) or leaders.left_out(ground)
    return {COIN_FAMILY: trades, leaders.FAMILY: leads, **more}


def _cell(tries: int, last: object, empty: str, more: str) -> str:
    if tries:
        said = f"{_tries(tries)}, last day {last}"
        return f"{said}. {more}" if more else said
    # Few years to search or a few stocks left out are no reason why nobody has looked; a missing
    # file is one.
    return empty or (f"{NOBODY}. {more}" if more.startswith("This") else more or NOBODY)


def _tries(count: int) -> str:
    return f"{count} {'try' if count == 1 else 'tries'}"


def _no_data(ground: str) -> str:
    """What is missing before this ground can be searched, or nothing."""
    place = GROUNDS[ground]
    try:
        held = len(place.symbols())
    except BarsStoreError:
        if not place.coins:
            raise
        return "no data yet: the files of the coins are not on this computer"
    if held >= MIN_MARKETS:
        return ""
    said = place.held(held)
    return f"no data yet: {said[0].lower()}{said[1:]}, and {MIN_MARKETS} are needed"
