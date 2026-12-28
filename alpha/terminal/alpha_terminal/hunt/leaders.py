"""Leaders: a stock ranked by what its sector did in the last week or month.

News is said to reach some stocks late, so a stock may follow the large names of its sector. The
value of a stock is the return of the fund of its sector. On a day on which the library has no such
return, it is the mean return of the ten names of the sector with the most money traded over the
past 60 days, the stock itself left out. Only the sectors are used: a search over all pairs of
stocks finds thousands of links that are only luck.

The sectors are those of the newest screener copy that `kept` holds. It knows today's sector and no
older one, and the idea says so. In the search only names of the search's half are in the ten.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

import numpy as np
import pandas as pd

from alpha_terminal.hunt.reading import HOLDS
from alpha_terminal.hunt.signals import NONE, SIDES, Scores
from alpha_terminal.hunt.store import Idea
from alpha_terminal.kept.store import screener_folder
from alpha_terminal.research.bars_store import BarsStoreError

MAKER = FAMILY = "leaders"
GROUND = "stocks"
BACK = {5: "last week", 20: "last month"}
TEN, MONEY_DAYS = 10, 60
WHY = (
    "News is said to reach some stocks days after the large names of their sector. The sectors are "
    "those of today, also for past days."
)
FUNDS = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Energy": "XLE",
    "Healthcare": "XLV",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Communication Services": "XLC",
    "Real Estate": "XLRE",
}


def sectors() -> dict[str, str]:
    """The sector of each name in the newest screener copy that can be read; empty without one."""
    for path in sorted(screener_folder().glob("*.parquet"), reverse=True):
        try:
            rows = pd.read_parquet(path, columns=["symbol", "sector"]).dropna()
        except (OSError, ValueError, KeyError):
            continue
        rows = rows[rows["sector"].str.strip() != ""]
        return dict(zip(rows["symbol"], rows["sector"], strict=True))
    return {}


def needs(ground: object) -> str:
    """What is missing before this ground can have leaders, or nothing."""
    if ground.name != GROUND:
        return "only for stocks"
    if sectors().keys().isdisjoint(ground.symbols()):
        return "no data yet: sectors (a daily scan keeps them)"
    return ""


def left_out(ground: object) -> str:
    """How many stocks have no leader because their sector is not known, or nothing."""
    none = len(set(ground.symbols()) - sectors().keys())
    return (
        "" if needs(ground) or not none else f"This leaves out {none} stocks without a known sector"
    )


def _code(back: int, side: str) -> str:
    return (
        "from alpha_terminal.hunt.leaders import table\n\n\n"
        "def factor(p):\n"
        f'    return table(p, {back}, "{side}")\n'
    )


def leader_ideas(ground: object, view: pd.DataFrame) -> Iterator[Idea]:
    if needs(ground):
        return
    for back, side, hold in product(BACK, SIDES, HOLDS):
        yield Idea(
            name=f"its sector's {BACK[back]}, {side}est third, {hold} days",
            kind="rank",
            body=f"{back}|{side}\n{_code(back, side)}",
            ground=ground.name,
            family=FAMILY,
            hold=hold,
            against=ground.against["rank"],
            cost=ground.cost,
            why=WHY,
            other_side=NONE,
            maker=MAKER,
        )


def _funds(index: pd.Index) -> pd.DataFrame:
    """The closes of the funds on the days of the part that is read, and on no other."""
    from alpha_terminal.hunt.makers import GROUNDS  # here, because `makers` lists this maker

    try:
        close = GROUNDS["funds"].load().close
    except BarsStoreError:
        return pd.DataFrame(index=index)
    return close.reindex(index)


def _of_the_ten(moves: pd.DataFrame, money: pd.DataFrame) -> pd.DataFrame:
    """For each name the mean move of the ten largest of the others."""
    usable = money.where(moves.notna())
    values, found = moves.fillna(0.0).to_numpy(), {}
    # Eleven places: a name among the ten largest makes room for the next one.
    order = usable.rank(axis=1, ascending=False, method="first").to_numpy()
    for at, name in enumerate(moves.columns):
        mine = order[:, [at]]
        others = np.where(mine <= TEN, TEN + 1, TEN)
        taken = (order <= others) & np.isfinite(order)
        taken[:, at] = False
        count = taken.sum(axis=1)
        total = (values * taken).sum(axis=1)
        found[name] = np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)
    return pd.DataFrame(found, index=moves.index)


def values(panel: object, back: int) -> pd.DataFrame:
    """The return of its sector over the last `back` days, as known at each close."""
    known, close = sectors(), panel.close
    funds = _funds(close.index).pct_change(back, fill_method=None)
    moves = close.pct_change(back, fill_method=None)
    money = (close * panel.volume).rolling(MONEY_DAYS, min_periods=1).mean()
    found = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    by_sector: dict[str, list] = {}
    for name in close.columns:
        if str(name) in known:
            by_sector.setdefault(known[str(name)], []).append(name)
    for sector, members in by_sector.items():
        mean, fund = _of_the_ten(moves[members], money[members]), FUNDS.get(sector)
        # Day by day: a fund that began later must not change what was known before it.
        found[members] = mean.apply(funds[fund].combine_first) if fund in funds else mean
    return found.replace([np.inf, -np.inf], np.nan)


def idea_table(idea: object, scores: Scores) -> pd.DataFrame:
    back, _, side = idea.body.partition("\n")[0].partition("|")
    key = f"{MAKER} {back}"
    if key not in scores.kept:
        scores.kept[key] = values(scores.panel, int(back))
    found = scores.kept[key]
    return found if side == "high" else -found


def table(panel: object, back: int, side: str) -> pd.DataFrame:
    """The same values for `panel_test`."""
    found = values(panel, back)
    return found if side == "high" else -found
