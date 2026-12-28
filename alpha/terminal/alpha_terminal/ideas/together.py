"""Do my ideas move together: ideas that win and lose on the same days are one bet.

Example prompt: "Do my saved ideas move together?"

The number of separate bets is 1 divided by the average of all squared entries of the correlation
matrix, the diagonal included: n / (sum of the squared eigenvalues / n). Equal ideas give 1, and n
ideas that have nothing to do with each other give n.

Why it is built this way: only days on which every idea has data can compare them. A return of
another day (a weekend of a coin beside a stock) is compounded into the next common day, so it is
not lost. Nothing is run again: the returns are those the runs stored, or those the daily scan
wrote for the followed ideas. So the call is a reading and adds no row to the ledger. The table
grows with the square of the number of ideas, so the text shows what fits, says how much it does
not show, and `data` holds the rest.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import combinations

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import SURVIVORS, RecordedError, find_row, warnings_of
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures, measured_bars_per_year
from alpha_terminal.engine.walkforward import sharpe
from alpha_terminal.follow.book import GONE, active, cost_words, journal, newest_seen, tested_as
from alpha_terminal.ideas.saved import SavedIdeaError, load_ideas
from alpha_terminal.journal import JournalError
from alpha_terminal.reports.ideas import KINDS
from alpha_terminal.reports.words import NOT_DEFINED, kind_words, market_parts
from alpha_terminal.text import MAX_TEXT, Reading, cut, day, fit, table

DAY = 86400
FEW_DAYS = 60
KEEP_RETURNS = (*KINDS, "rank_account", "pair_trade")  # the kinds that store one for each bar
STILL = 1e-12  # a spread below this is rounding: the series does not move
BEST_SETTINGS = "These are the returns of its best settings, chosen on the same bars."
OPPOSITE = (
    "Ideas that move against each other (correlation near -1) also count as one bet, "
    "but they cancel each other."
)
CARRIED = "A return between two common days is counted on the next common day."
NAME = 30  # characters of a name in the text; `data` holds the whole name
SAID = 600  # characters for the lines on what was left out
FIRST_PAIRS = 3  # the pairs that lost together most often stay longer than the ideas do
# More than these can never fit in the text, and `fit` would try them one by one.
MOST_IDEAS, MOST_PAIRS = 20, MAX_TEXT // 50


class _LeftOut(ValueError):
    """The idea has no returns to compare; the message says why."""


@dataclass(frozen=True)
class _Idea:
    name: str
    run: int
    symbol: str
    about: str  # the run, the market, the commission and what must be said beside them
    doubts: tuple[str, ...]  # what `about` says against the figures
    pct: float  # the commission a side
    days: np.ndarray  # the UTC day number of each return, rising; a day may come more than once
    returns: np.ndarray

    def on(self, common: np.ndarray) -> np.ndarray:
        """One return for each common day, with the returns since the common day before it."""
        place = np.searchsorted(common, self.days)
        used = (self.days >= common[0]) & (place < len(common))
        growth = np.ones(len(common))
        np.multiply.at(growth, place[used], 1 + self.returns[used])
        return growth - 1


@dataclass(frozen=True)
class Joined:
    """The chosen ideas on the days they share."""

    ideas: list[_Idea]
    left_out: list[str]  # one line for each idea that is left out, with the reason
    returns: pd.DataFrame  # one column an idea, one row a common UTC day; empty with `too_few`
    too_few: str = ""  # why these ideas cannot be compared


# --- the ideas ------------------------------------------------------------------------------------


def _stored(name: str, run: int) -> _Idea:
    """The idea of a recorded run, with the returns the run stored."""
    row = find_row(run)
    kind = row.get("kind")
    if kind not in KEEP_RETURNS:
        raise _LeftOut(f"a run of the kind {kind_words(kind)} keeps no daily returns.")
    if "error" in (row.get("labels") or []):
        raise _LeftOut("the run ended with an error, so it has no returns.")
    result = load_result(row.get("result_sha256") or "")
    if not result["returns"]:
        raise _LeftOut("the run has no returns.")
    pct = float((row.get("costs") or {}).get("pct") or 0.0)
    symbol, frame = market_parts(row)
    market = f"{symbol} {frame}".strip()
    known = "" if name == f"run {run}" else f"run {run}, "
    doubts = (*warnings_of(row), *([BEST_SETTINGS] if kind == "walkforward" else []))
    about = " ".join([f"{known}{market}, {cost_words(pct)}.", *doubts])
    days = np.array(result["ts"], dtype="int64") // DAY
    returns = np.array(result["returns"], dtype="float64")
    return _Idea(name, run, symbol, about, doubts, pct, days, returns)


def _paper(rows: Sequence[Mapping], plan: Mapping) -> _Idea:
    """A followed idea, with the newest value of each day; a day that lost its bar has no data."""
    seen = newest_seen(rows, plan["follow"])
    seen = {on: value for on, value in seen.items() if value.position != GONE.position}
    if not seen:
        raise _LeftOut("it has no completed day on paper yet.")
    pct = float(plan["options"]["commission_pct"])
    about = (
        f"paper days after {plan['start']}, {tested_as(plan)}, {plan['symbol']} 1d, "
        f"{cost_words(pct)}."
    )
    days = np.array(list(seen), dtype="datetime64[D]").astype("int64")
    returns = np.array([value.ret for value in seen.values()])
    return _Idea(plan["name"], plan["run"], plan["symbol"], about, (), pct, days, returns)


def _named[T](
    asked: list[tuple[str, T]], names: Sequence[str] | None, why: str
) -> tuple[list[tuple[str, T]], list[str]]:
    """The pairs with one of these names, and a line for each name without one; None takes all."""
    if names is None:
        return asked, []
    wanted = [" ".join(name.split()) for name in ([names] if isinstance(names, str) else names)]
    known = [name for name, _ in asked]
    said = [f"Left out: {cut(n, NAME)}: {why}" for n in dict.fromkeys(wanted) if n not in known]
    return [pair for pair in asked if pair[0] in wanted], said


def _recorded_ideas(
    names: Sequence[str] | None, runs: Sequence[int] | None
) -> tuple[list[_Idea], list[str]]:
    """The usable ideas, and one line for each that is left out."""
    if runs is None:
        asked = [(idea["name"], idea["run"]) for idea in load_ideas()]
    else:
        asked = [(f"run {run}", run) for run in dict.fromkeys(runs)]
    asked, left_out = _named(asked, names, "no idea is saved as this.")
    ideas = []
    for name, run in asked:
        try:
            ideas.append(_stored(name, run))
        except (_LeftOut, RecordedError, RunStoreError) as error:
            left_out.append(f"Left out: {cut(name, NAME)}: {error}")
    return ideas, left_out


def _paper_ideas(
    names: Sequence[str] | None, runs: Sequence[int] | None
) -> tuple[list[_Idea], list[str]]:
    """The same for the followed ideas; what is wrong with the journal is said with them."""
    rows, said = journal().read()
    plans = active(rows)
    if runs is not None:
        followed = {plan["run"] for plan in plans}
        said += [
            f"Left out: run {run}: it is not followed on paper."
            for run in dict.fromkeys(runs)
            if run not in followed
        ]
        plans = [plan for plan in plans if plan["run"] in runs]
    known = [(plan["name"], plan) for plan in plans]
    pairs, unknown = _named(known, names, "it is not followed on paper.")
    said += unknown
    ideas = []
    for _, plan in pairs:
        try:
            ideas.append(_paper(rows, plan))
        except _LeftOut as error:
            said.append(f"Left out: {cut(plan['name'], NAME)}: {error}")
    return ideas, said


def joined_returns(
    names: Sequence[str] | None = None, runs: Sequence[int] | None = None, paper: bool = False
) -> Joined:
    """The saved ideas, or these runs, or the followed ideas' paper days, on their common days."""
    ideas, said = _paper_ideas(names, runs) if paper else _recorded_ideas(names, runs)
    if len(ideas) < 2:
        kind = "followed ideas with days on paper" if paper else "ideas with daily returns"
        need = f"This needs at least two {kind}, and here the number is {len(ideas)}."
        return Joined(ideas, said, pd.DataFrame(), need)
    common = reduce(np.intersect1d, [idea.days for idea in ideas])
    if len(common) < 2:
        need = (
            "This needs at least two days on which every idea has data, and here the number is "
            f"{len(common)}; choose runs over the same years with runs=."
        )
        return Joined(ideas, said, pd.DataFrame(), need)
    returns = pd.DataFrame(
        np.column_stack([idea.on(common) for idea in ideas]),
        index=pd.to_datetime(common * DAY, unit="s"),
        columns=[idea.name for idea in ideas],
    )
    return Joined(ideas, said, returns)


# --- the figures ----------------------------------------------------------------------------------


def _correlations(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The correlation matrix, nan for an idea that does not move, and which ideas move."""
    moves = returns.std(axis=1, ddof=1) > STILL
    found = np.full((len(returns), len(returns)), np.nan)
    if moves.any():
        found[np.ix_(moves, moves)] = np.corrcoef(returns[moves])
    return found, moves


def _figures(common: np.ndarray, returns: np.ndarray) -> dict:
    """Return a year, volatility, Sharpe and deepest fall; None for one that is not defined."""
    stamps = common * float(DAY)
    equity = np.cumprod(1 + returns)
    with call("look"):  # the notes of the curve go into the call state
        year, _, fall = curve_figures(np.c_[stamps, equity].tolist(), 1.0, float(equity[-1]))
    root = math.sqrt(measured_bars_per_year(stamps) or 0.0)
    spread = float(np.std(returns, ddof=1))
    return {
        "year_pct": year if math.isfinite(year) else None,
        "volatility_pct": spread * root * 100,
        "sharpe": sharpe(returns) * root if spread > STILL else None,
        "worst_fall_pct": fall,
    }


def _compare(ideas: Sequence[_Idea], common: np.ndarray, returns: np.ndarray) -> dict:
    correlations, moves = _correlations(returns)
    pairs = list(combinations(range(len(ideas)), 2))
    defined = [correlations[a, b] for a, b in pairs if moves[a] and moves[b]]
    squares = correlations[np.ix_(moves, moves)] ** 2
    return {
        "common_days": len(common),
        "ideas": [
            {
                "name": idea.name,
                "about": idea.about,
                "commission_pct": idea.pct,
                **_figures(common, own),
            }
            for idea, own in zip(ideas, returns, strict=True)
        ],
        "correlations": [[None if np.isnan(c) else float(c) for c in row] for row in correlations],
        "average_correlation": float(np.mean(defined)) if defined else None,
        "both_lost": [
            (ideas[a].name, ideas[b].name, float(np.mean((returns[a] < 0) & (returns[b] < 0))))
            for a, b in pairs
        ],
        "mix": _figures(common, returns.mean(axis=0)),
        "moving": int(moves.sum()),
        "bets": float(1 / squares.mean()) if defined else None,
    }


# --- the text -------------------------------------------------------------------------------------


def _shown(value: float | None, unit: str = "") -> str:
    return NOT_DEFINED if value is None else f"{value:,.2f}{unit}"


def _correlation_table(data: Mapping, count: int) -> str:
    """The correlations between the first `count` ideas."""
    rows = [row[:count] for row in data["correlations"][:count]]
    numbers = [str(k) for k in range(1, len(rows) + 1)]
    return table(
        [["", *numbers]]
        + [
            [f"{number} {cut(idea['name'], NAME)}", *map(_shown, row)]
            for number, idea, row in zip(numbers, data["ideas"][:count], rows, strict=True)
        ]
    )


def _figure_table(data: Mapping, count: int) -> str:
    """The figures of the first `count` ideas and of the mix of all of them."""
    rows = [["", "a year", "volatility", "Sharpe", "deepest fall"]]
    for row in [*data["ideas"][:count], {"name": "Equal-weight mix", **data["mix"]}]:
        rows.append(
            [
                cut(row["name"], NAME),
                _shown(row["year_pct"], "%"),
                _shown(row["volatility_pct"], "%"),
                _shown(row["sharpe"]),
                _shown(row["worst_fall_pct"], "%"),
            ]
        )
    return table(rows)


def _bets_lines(data: Mapping) -> list[str]:
    moving, count = data["moving"], len(data["ideas"])
    if data["bets"] is None:
        return ["Separate bets: not computed, because fewer than two ideas moved."]
    who = f"These {count} ideas" if moving == count else f"The {moving} ideas that moved"
    lines = [f"{who} behave like about {data['bets']:.1f} separate bets."]
    if any(c is not None and c < 0 for row in data["correlations"] for c in row):
        lines.append(OPPOSITE)
    return lines


def said_lines(said: Sequence[str], limit: int = SAID) -> list[str]:
    """What was left out and why; a long list is cut, and the rest is counted."""

    def left_out(count: int) -> str:
        return f"Lines like these that are not shown: {count}." if count else ""

    return [fit([], said, [], left_out=left_out, limit=limit)] if said else []


def _not_shown(ideas: Sequence[_Idea], total: int, pairs: str) -> str:
    """How much the text leaves away, with what must be said beside the figures of those ideas."""
    if not ideas:
        return f"Not shown to keep this short: {pairs}, which lost together no more often."
    costs = [idea.pct for idea in ideas]
    against = Counter(doubt for idea in ideas for doubt in idea.doubts)
    if free := costs.count(0):
        against[f"{cost_words(0)}."] = free
    return " ".join(
        [
            f"Not shown to keep this short: {len(ideas)} of the {total} ideas and {pairs}. "
            "These ideas count in the average, the mix and the separate bets. Their commission is "
            f"{min(costs):.2f}% to {max(costs):.2f}% a side. To see them, choose runs with runs=.",
            *(f"For {count} of these ideas: {doubt}" for doubt, count in against.items()),
        ]
    )


def _text(ideas: Sequence[_Idea], said: Sequence[str], common: np.ndarray, data: Mapping) -> str:
    few = " (few common days)" if len(common) < FEW_DAYS else ""
    head = (
        f"{len(ideas)} ideas on {len(common):,} common days{few}, "
        f"{day(int(common[0]) * DAY)} to {day(int(common[-1]) * DAY)}. {CARRIED}"
    )
    pairs = sorted(data["both_lost"], key=lambda pair: -pair[2])
    # `fit` takes from the end: the other pairs go first, then the ideas, then the first pairs.
    items = [*pairs[:FIRST_PAIRS], *ideas[:MOST_IDEAS], *pairs[FIRST_PAIRS:MOST_PAIRS]]

    def split(shown: Sequence) -> tuple[list[_Idea], list[tuple]]:
        own = [item for item in shown if isinstance(item, _Idea)]
        return own, [item for item in shown if not isinstance(item, _Idea)]

    def draw(shown: Sequence) -> list[str]:
        own, lost = split(shown)
        return [
            *(f"{k}. {cut(idea.name, NAME)}: {idea.about}" for k, idea in enumerate(own, start=1)),
            *said_lines(said),
            "Correlation of the returns:",
            _correlation_table(data, len(own)),
            f"Average correlation of the pairs: {_shown(data['average_correlation'])}.",
            *(
                f"{cut(a, NAME)} and {cut(b, NAME)}: both lost on {share * 100:.0f}% "
                "of the common days."
                for a, b, share in lost
            ),
            "Each idea alone and the mix, over the common days. The mix is put back to equal parts "
            "each common day, and that costs nothing here:",
            _figure_table(data, len(own)),
        ]

    def left_out(count: int) -> str:
        own, lost = split(items[: len(items) - count])
        if len(own) == len(ideas) and len(lost) == len(pairs):
            return ""
        hidden = f"{len(pairs) - len(lost)} of the {len(pairs)} pairs"
        return _not_shown(ideas[len(own) :], len(ideas), hidden)

    return fit([head], items, [*_bets_lines(data), SURVIVORS], left_out=left_out, draw=draw)


def ideas_together(runs: Sequence[int] | None = None, *, paper: bool = False) -> Reading:
    """How the saved ideas, or the runs with these numbers, move together; print the answer.

    With `paper=True` it reads the days the followed ideas made on paper instead of their tests.
    """
    try:
        found = joined_returns(runs=runs, paper=paper)
    except (SavedIdeaError, JournalError) as error:
        return Reading(str(error), {})
    ideas, said = found.ideas, found.left_out
    if found.too_few:
        return Reading("\n".join([found.too_few, *said_lines(said)]), {"left_out": said})
    common = found.returns.index.as_unit("s").asi8 // DAY
    data = {**_compare(ideas, common, found.returns.to_numpy().T), "left_out": said}
    return Reading(_text(ideas, said, common, data), data)
