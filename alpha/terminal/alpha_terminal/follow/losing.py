"""A followed idea run again on the newest bars, and laid out for `why_losing`.

`followed_run` is the rerun beside the lines of the journal, which `follow_health` reads too;
`on_paper` adds the days since the start for the question why the idea loses.

Why it is built this way: the journal holds the day, the position and the return, but no trades, and
both questions need trades. So the followed script runs once more on the newest bars, the way
the daily update runs it, and the result takes the shape of a recorded run. The journal stays the
record: where the rerun reads a day differently, the text says so and gives what the paper account
of the journal lost. Nothing is written, neither to the journal nor to the ledger.

The rerun keeps its one added flat bar, so a trade that is still open has an exit to count up to.
The days to look at end before it: closing the open trade there may cost a commission, which is no
loss of any day.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from alpha_terminal.engine.loss_parts import DAY, Stretch, deepest_fall, midnight
from alpha_terminal.engine.recorded import Recorded, RecordedError, find_row, said_of
from alpha_terminal.engine.run_series import equity_by_bar
from alpha_terminal.follow.book import (
    GONE,
    HUNT,
    PROBLEMS,
    ROUNDING,
    PaperDays,
    active,
    cost_words,
    error_words,
    journal,
    paper_days,
)
from alpha_terminal.follow.replay import Seen, data_files, read_bars, replay
from alpha_terminal.follow.show import FEW_DAYS
from alpha_terminal.journal import JournalError
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import cut, day


class NotFollowed(RecordedError):
    """No idea is followed under that name."""


def _count(days: int) -> str:
    return f"{days} day{'' if days == 1 else 's'}"


@dataclass(frozen=True)
class PaperRun:
    """One followed idea, run again on the newest bars, beside what the journal says of it."""

    plan: Mapping  # the first line of the follow
    rec: Recorded  # the rerun, with the added flat bar
    latest: Mapping[str, Seen]  # each day since the start as the rerun reads it
    rows: tuple[Mapping, ...]  # its own lines in the journal, oldest first
    problems: tuple[str, ...]  # what is wrong with the journal

    @property
    def account(self) -> PaperDays:
        """The days in the journal, as the paper account counts them."""
        return paper_days(self.rows, self.plan["follow"])

    @property
    def made(self) -> float:
        """The return of the paper account so far, as `followed()` prints it."""
        return math.prod(1 + ret for ret in self.account.returns.values()) - 1


@dataclass(frozen=True)
class OnPaper:
    """One followed idea, run again on the newest bars."""

    plan: Mapping  # the first line of the follow
    rec: Recorded  # the rerun, with the added flat bar
    equity: pd.Series  # the account from the close of the start day to the last real close
    latest: Mapping[str, Seen]  # each day since the start as the rerun reads it
    account: Mapping[str, float]  # what the paper account made on each day in the journal
    problems: tuple[str, ...]  # what is wrong with the journal

    @property
    def who(self) -> str:
        return f'"{self.plan["name"]}"'

    @property
    def start_ts(self) -> int:
        return int(self.equity.index[0])

    @property
    def last_real(self) -> int:
        return int(self.equity.index[-1])

    @property
    def days(self) -> int:
        return len(self.latest)

    @property
    def days_words(self) -> str:
        return _count(self.days)

    def headline(self) -> str:
        plan = self.plan
        hold = f", each match held for {plan['hold']} bars" if plan["hold"] else ""
        line = (
            f"{self.who}: {plan['symbol']} daily bars, {cost_words(self.rec.cost_pct)}{hold}. "
            f"Followed since {plan['start']}, {self.days_words} up to {day(self.last_real)}. "
            f"The figures come from a rerun of run {plan['run']} on the newest bars."
        )
        return " ".join([line, *said_of(self.rec.row)])

    def beside_journal(self, stretch: Stretch) -> tuple[list[str], dict]:
        """What to say about the journal beside the rerun, and the figures behind it."""
        first, last = day(stretch.start), day(stretch.end)
        inside = [ret for on, ret in self.account.items() if first < on <= last]
        lost = 1 - math.prod(1 + ret for ret in inside)
        differ = sum(
            abs(self.latest.get(on, GONE).ret - ret) > ROUNDING for on, ret in self.account.items()
        )
        missing = len(self.latest.keys() - self.account.keys())
        lines = list(self.problems)
        if differ:
            lines.append(
                f"On {_count(differ)} since the start the rerun gives another return than the "
                "journal: LSE changed its history, or the script reads later bars. The journal is "
                f"the record: its paper account {'lost' if lost >= 0 else 'gained'} "
                f"{abs(lost):.1%} in this stretch. The shares come from the rerun."
            )
        if missing:
            lines.append(
                f"{_count(missing)} since the start {'is' if missing == 1 else 'are'} not in the "
                "journal yet; the next daily scan adds what is missing."
            )
        if self.days < FEW_DAYS:
            lines.append(
                f"Only {_count(self.days)} {'is' if self.days == 1 else 'are'} followed. "
                "That says little about a cause."
            )
        return lines, {"days": self.days, "days_differ": differ, "journal_lost": lost}


def _find(name: str) -> tuple[Mapping, list[dict], list[str]]:
    """The first line of the follow of `name`, every line of the journal, and what is wrong."""
    try:
        rows, problems = journal().read()
    except JournalError as error:
        raise RecordedError(str(error)) from None
    plans = active(rows)
    wanted = " ".join(name.split())
    if found := next((plan for plan in plans if plan["name"] == wanted), None):
        return found, rows, problems
    if plans:
        names = ", ".join(f'"{plan["name"]}"' for plan in plans)
        said = f'There is no followed idea "{cut(wanted, 80)}"; the ideas followed now: {names}.'
    else:
        said = "No idea is followed yet. Save an idea, then follow it."
    raise NotFollowed(" ".join([said, *problems]))


def _again(plan: Mapping, rows: list[dict], problems: list[str], api: TerminalApi) -> PaperRun:
    """The rerun in the shape of a recorded run, beside the lines of the journal."""
    if plan.get("kind") == HUNT:
        raise RecordedError(
            f'"{plan["name"]}" is an idea of the edge hunt. It holds many markets and has no list '
            "of trades to read here. Its paper days are in followed() from alpha_terminal.follow."
        )
    row = find_row(plan["run"])
    try:
        files = data_files()
        seen = replay(plan, read_bars(api, plan["symbol"], Pacer()), files)
    except PROBLEMS as error:
        raise RecordedError(
            f'"{plan["name"]}" cannot be run again now: {error_words(error)}'
        ) from None
    ts = seen.bars["ts"]
    row = {
        **row,
        "bars_from": int(ts.iloc[0]),
        "bars_to": int(ts.iloc[-1]),
        "bar_count": len(ts),
        "readings": {"netProfit": seen.made},  # `equity_by_bar` reads it
    }
    rec = Recorded(row, plan["script"], seen.bars, files, seen.result)
    own = tuple(line for line in rows if line["follow"] == plan["follow"])
    return PaperRun(plan, rec, seen.days, own, tuple(problems))


def followed_run(name: str, api: TerminalApi) -> PaperRun:
    """The followed idea `name`, run again; it writes nothing. RecordedError when it cannot be."""
    return _again(*_find(name), api)


def on_paper(name: str, start: object, end: object, api: TerminalApi) -> OnPaper:
    """The followed idea `name`, run again; RecordedError when there is no loss to explain."""
    plan, rows, problems = _find(name)
    began = midnight(plan["start"])
    if any(midnight(given) < began for given in (start, end) if given is not None):
        raise RecordedError(
            f"This idea is followed since {plan['start']}. "
            f"For earlier days ask about run {plan['run']}."
        )
    paper = _again(plan, rows, problems, api)
    rec = paper.rec
    if not paper.latest:
        raise RecordedError(
            f'"{plan["name"]}" is followed since {plan["start"]}, and no day is completed since.'
        )
    whole = equity_by_bar(rec)
    ts = whole.index.to_numpy()
    base = max(int(ts.searchsorted(began + DAY)) - 1, 0)
    equity = whole.iloc[base : int(ts.searchsorted(rec.bars["ts"].iloc[-2], side="right"))]
    if equity.iloc[-1] > 0 and deepest_fall(equity) is None:
        raise RecordedError(
            f'On the newest bars "{plan["name"]}" never closed below an earlier high since '
            f"{plan['start']}, and its paper return so far is {paper.made:+.2%}."
        )
    return OnPaper(plan, rec, equity, paper.latest, paper.account.returns, paper.problems)
