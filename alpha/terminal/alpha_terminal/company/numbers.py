"""What was known about a company on each day: sales, profit, value, and the nine F-score parts.

Why it is built this way: `history` walks through the filings in order and works out each row from
the figures filed up to that day alone, so a correction changes later rows and never an earlier one.
A row counts from the US business morning after its filing day (`facts.known_days`). The nine parts
are those of Piotroski 2000, "Value Investing: The Use of Historical Financial Statement Information
to Separate Winners from Losers" (Journal of Accounting Research 38). A part whose figures are
missing is unknown (NaN), never 0: a bank reports no current assets.

Share counts need one more step. LSE's prices are adjusted for every later split and a report's
share count is not, so price times shares would be wrong by the split. The reports show the split
themselves: the next one tells last year's average share count again, on the new basis. `splits`
finds these jumps, and `shares` is given on today's basis, like the price. That uses later reports,
but it changes price and shares by the same factor, so the company's value on a day stays the same.
A corrected share count jumps too, and the price does not follow it. The count of shares on the
first page of a report tells the two apart; without it, `splits` asks that the whole report agrees.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd

from alpha_terminal.company.facts import COVER, known_days

YEAR = (350, 380)  # days in a fiscal year of 52 or 53 weeks, or of 12 months
PARTS = {
    "f_profit": "makes a profit",
    "f_cash": "makes cash",
    "f_better": "earns more on its assets than the year before",
    "f_cash_above": "makes more cash than profit",
    "f_debt": "has less long-term debt for its size",
    "f_liquid": "has more current assets for each current debt",
    "f_shares": "has not more shares",
    "f_margin": "has a higher gross margin",
    "f_turnover": "sells more for each dollar of assets",
}
MEASURES = ["revenue", "revenue_before", "income", "cash_flow", "assets", "equity", "shares"]
COLUMNS = ["filed", *MEASURES, "period_end", *PARTS, "f_score", "f_known"]
RATIOS = (1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100)
NEAR = 0.02
_Period = tuple[str, str]


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days + 1


class _Known:
    """The newest version of each figure among the filings seen so far."""

    def __init__(self) -> None:
        self._held: dict[str, dict[_Period, dict[int, float]]] = {}

    def add(self, name: str, order: int, period: _Period, value: float) -> None:
        self._held.setdefault(name, {}).setdefault(period, {})[order] = value

    def periods(self, name: str) -> dict[_Period, float]:
        found = self._held.get(name, {})
        return {period: by_tag[min(by_tag)] for period, by_tag in found.items()}


def _near(end: str, periods: Mapping[_Period, float], days: int, slack: int = 10) -> _Period | None:
    """The period of about `days` days that ends about one year before `end`."""
    for period in periods:
        gap = _days(period[1], end) - 1
        if YEAR[0] <= gap <= YEAR[1] and abs(_days(*period) - days) <= slack:
            return period
    return None


def last_year(periods: Mapping[_Period, float], end: str | None = None) -> tuple[float, str]:
    """The sum of the last twelve months, and the day it ends.

    Reports give a year, or the months since the year began. So: the last full year, plus the
    months since, less the same months of the year before.
    """
    dated = {p: v for p, v in periods.items() if p[0] and (end is None or p[1] <= end)}
    if not dated:
        return np.nan, ""
    newest = max(p[1] for p in dated)
    longest = min(p for p in dated if p[1] == newest)
    start, length = longest[0], _days(*longest)
    if YEAR[0] <= length <= YEAR[1]:
        return dated[longest], newest
    full = next(
        (p for p in dated if YEAR[0] <= _days(*p) <= YEAR[1] and abs(_days(p[1], start) - 2) <= 7),
        None,
    )
    before = _near(newest, dated, length)
    if length > YEAR[1] or full is None or before is None:
        return np.nan, newest
    return dated[full] + dated[longest] - dated[before], newest


def _newest(periods: Mapping[_Period, float]) -> tuple[float, str]:
    if not periods:
        return np.nan, ""
    period = max(periods, key=lambda p: (p[1], p[0]))
    return periods[period], period[1]


def _yearly(known: _Known, name: str) -> dict[str, float]:
    """The figures of full years by the day the year ended; for a balance, of that day."""
    return {
        p[1]: v
        for p, v in known.periods(name).items()
        if not p[0] or YEAR[0] <= _days(*p) <= YEAR[1]
    }


def _year_ends(incomes: Mapping[str, float]) -> list[str]:
    """The last three year ends, newest first, each about a year before the one after it."""
    ends = sorted(incomes, reverse=True)
    found = ends[:1]
    for end in ends[1:]:
        if len(found) < 3 and YEAR[0] <= _days(end, found[-1]) - 1 <= YEAR[1]:
            found.append(end)
    return found


def f_parts(known: _Known) -> dict[str, float]:
    """The nine parts for the last full year: 1, 0, or NaN when a figure is missing."""
    year = {name: _yearly(known, name) for name in _NEEDED}
    ends = [*_year_ends(year["income"]), "", "", ""][:3]

    def at(name: str, back: int) -> float:
        return year[name].get(ends[back], np.nan)

    def gross(back: int) -> float:
        told = at("gross_profit", back)
        return at("revenue", back) - at("cost", back) if np.isnan(told) else told

    def divided(top: float, bottom: float) -> float:
        return top / bottom if bottom and bottom > 0 else np.nan

    def debt(back: int) -> float:
        return divided(at("long_debt", back), (at("assets", back) + at("assets", back + 1)) / 2)

    # Each pair is (this year, the year before or 0): the part is 1 when the first is larger.
    pairs = {
        "f_profit": (at("income", 0), 0.0),
        "f_cash": (at("cash_flow", 0), 0.0),
        "f_better": tuple(divided(at("income", b), at("assets", b + 1)) for b in (0, 1)),
        "f_cash_above": (at("cash_flow", 0), at("income", 0)),
        "f_debt": (debt(1), debt(0)),
        "f_liquid": tuple(divided(at("current_assets", b), at("current_debts", b)) for b in (0, 1)),
        "f_margin": tuple(divided(gross(b), at("revenue", b)) for b in (0, 1)),
        "f_turnover": tuple(divided(at("revenue", b), at("assets", b + 1)) for b in (0, 1)),
    }
    parts = {
        name: np.nan if np.isnan(a) or np.isnan(b) else float(a > b)
        for name, (a, b) in pairs.items()
    }
    now, then = at("shares", 0), at("shares", 1)
    parts["f_shares"] = np.nan if np.isnan(now) or np.isnan(then) else float(now <= then)
    return {name: parts[name] for name in PARTS}


_NEEDED = (
    "income", "cash_flow", "assets", "long_debt", "current_assets", "current_debts", "shares",
    "gross_profit", "cost", "revenue",
)  # fmt: skip


def basis(jumps: Sequence[tuple[str, float]], after: str, until: str = "9999") -> float:
    """What one share of day `after` counts as on day `until`, by the splits between them."""
    return float(np.prod([factor for day, factor in jumps if after < day <= until]))


def _factor(ratio: float) -> float | None:
    """The split that a change of a share count looks like."""
    size = ratio if ratio > 1 else 1 / ratio
    near = next((r for r in RATIOS if abs(size / r - 1) <= NEAR), None)
    if near is None:
        return None
    return float(near) if ratio > 1 else 1 / near


def _cover_change(
    covers: pd.DataFrame, before: str, after: str, found: list[tuple[str, float]]
) -> float | None:
    """The change of the cover count between two filing days, or None when one has no count.

    The later filing must tell a count of its own: a company that stopped giving one would else
    show an old count twice, which looks like no change.
    """
    then, now = covers[covers["filed"] <= before], covers[covers["filed"] == after]
    if then.empty or now.empty:
        return None
    old, new = then.iloc[-1], now.iloc[-1]
    return new["value"] / old["value"] / basis(found, old["filed"], after)


def _split_in(
    changes: list[tuple[str, float]],
    covers: pd.DataFrame,
    after: str,
    form: str,
    found: list[tuple[str, float]],
) -> float | None:
    """The split that one filing shows, from (earlier filing day, change) of each period in it."""
    factors, fits, has_cover = [], [], False
    for before, ratio in changes:
        factor = _factor(ratio / basis(found, before, after))
        factors.append(factor)
        cover = _cover_change(covers, before, after, found)
        has_cover |= cover is not None
        if factor is None or cover is None:
            continue
        apart = abs(np.log(cover / factor))
        if apart < abs(np.log(cover)):
            fits.append((apart, factor))
    if has_cover:
        return min(fits)[1] if fits else None
    return factors[0] if len(set(factors)) == 1 and not form.endswith("/A") else None


def splits(facts: pd.DataFrame) -> list[tuple[str, float]]:
    """(filing day, factor): from that filing on, share counts are told on a new basis.

    A change that no split explains is a correction. The count on the cover decides; without one, a
    report that is no amendment must tell all its periods with the same change.
    """
    told = facts[facts["value"].gt(0)].sort_values(["filed", "form"])
    covers = told[told["name"].eq(COVER)].sort_values(["end", "filed"])
    changes: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    for _, period in told[told["name"].eq("shares")].groupby(["order", "start", "end"]):
        rows = period.drop_duplicates("filed", keep="last")
        days, values, forms = (rows[name].tolist() for name in ("filed", "value", "form"))
        for i in range(1, len(rows)):
            changes[days[i], forms[i]].append((days[i - 1], values[i] / values[i - 1]))
    found: list[tuple[str, float]] = []
    for after, form in sorted(changes):
        if found and found[-1][0] == after:
            continue
        factor = _split_in(changes[after, form], covers, after, form, found)
        if factor is not None:
            found.append((after, factor))
    return found


def history(facts: pd.DataFrame) -> pd.DataFrame:
    """One row for each day on which new figures counted, from all figures that counted by then.

    The index is that day, the US business day after the filing day; `filed` is the newest filing
    day in the row. `revenue`, `revenue_before` (the same twelve months a year earlier), `income`
    and `cash_flow` are of the last twelve months; `assets` and `equity` of the newest balance;
    `shares` on today's split basis.
    """
    known, rows = _Known(), {}
    jumps = splits(facts)
    ordered = facts[facts["name"].ne(COVER)].sort_values(["filed", "form"])
    for day, new in ordered.groupby(known_days(ordered["filed"]), sort=True):
        for fact in new.itertuples():
            known.add(fact.name, fact.order, (fact.start, fact.end), fact.value)
        filed = new["filed"].iloc[-1]
        row: dict = {"filed": filed}
        sales = known.periods("revenue")
        row["revenue"], row["period_end"] = last_year(sales)
        cut = _a_year_before(row["period_end"])
        row["revenue_before"] = last_year(sales, cut)[0] if cut else np.nan
        for name in ("income", "cash_flow"):
            row[name] = last_year(known.periods(name))[0]
        for name in ("assets", "equity"):
            row[name] = _newest(known.periods(name))[0]
        row["shares"] = _newest(known.periods("shares"))[0] * basis(jumps, filed)
        parts = f_parts(known)
        told = [v for v in parts.values() if not np.isnan(v)]
        row |= parts | {"f_score": sum(told) if told else np.nan, "f_known": len(told)}
        rows[day] = row
    table = pd.DataFrame.from_dict(rows, orient="index", columns=COLUMNS)
    table.index = pd.DatetimeIndex(table.index, name="known")
    return table


def _a_year_before(end: str) -> str:
    """A day that lies after the end of the same period last year and before the next one."""
    if not end:
        return ""
    return (date.fromisoformat(end) - timedelta(days=YEAR[0])).isoformat()


def on_days(table: pd.DataFrame, days: pd.DatetimeIndex, oldest: int = 200) -> pd.DataFrame:
    """The rows of `history` on daily bars: the figures that counted by each bar's day.

    They counted from the morning of day D in New York and the bar of day D ends when D ends, so a
    trade on it is a trade at the next open. A row older than `oldest` days is empty: a company that
    stopped filing has no numbers.
    """
    filled = table.assign(known_on=table.index).reindex(days, method="ffill")
    age = pd.Series(days, index=days) - filled.pop("known_on")
    filled.loc[~(age <= pd.Timedelta(days=oldest))] = np.nan
    return filled
