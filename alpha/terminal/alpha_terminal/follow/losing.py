"""A followed idea laid out for `why_losing`: its rerun, its days since the start, its journal.

Why it is built this way: the journal holds the day, the position and the return, but no trades, and
the causes of a loss need trades. So the followed script runs once more on the newest bars, the way
the daily update runs it, and the result takes the shape of a recorded run. The journal stays the
record: where the rerun reads a day differently, the text says so and gives the journal's own loss.
Nothing is written, neither to the journal nor to the ledger.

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
from alpha_terminal.engine.recorded import Recorded, RecordedError, find_row, warnings_of
from alpha_terminal.engine.run_series import equity_by_bar
from alpha_terminal.follow.book import (
    GONE,
    PROBLEMS,
    ROUNDING,
    active,
    cost_words,
    error_words,
    journal,
    newest_seen,
    paper_returns,
)
from alpha_terminal.follow.replay import Replay, Seen, data_files, read_bars, replay
from alpha_terminal.follow.show import FEW_DAYS
from alpha_terminal.home.bars import Pacer
from alpha_terminal.journal import JournalError
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import cut, day


def _count(days: int) -> str:
    return f"{days} day{'' if days == 1 else 's'}"


@dataclass(frozen=True)
class OnPaper:
    """One followed idea, run again on the newest bars."""

    plan: Mapping  # the first line of the follow
    rec: Recorded  # the rerun, with the added flat bar
    equity: pd.Series  # the account from the close of the start day to the last real close
    latest: Mapping[str, Seen]  # each day since the start as the rerun reads it
    written: Mapping[str, Seen]  # each day in the journal, by its newest reading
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
        return " ".join([line, *warnings_of(self.rec.row)])

    def beside_journal(self, stretch: Stretch) -> tuple[list[str], dict]:
        """What to say about the journal beside the rerun, and the figures behind it."""
        first, last = day(stretch.start), day(stretch.end)
        inside = [seen.ret for on, seen in self.written.items() if first < on <= last]
        lost = 1 - math.prod(1 + ret for ret in inside)
        differ = sum(
            abs(self.latest.get(on, GONE).ret - seen.ret) > ROUNDING
            for on, seen in self.written.items()
        )
        missing = len(self.latest.keys() - self.written.keys())
        lines = list(self.problems)
        if differ:
            lines.append(
                f"On {_count(differ)} since the start the rerun gives another return than the "
                "journal: LSE changed its history, or the script reads later bars. The journal is "
                f"the record: it {'lost' if lost >= 0 else 'gained'} {abs(lost):.1%} in this "
                "stretch. The shares come from the rerun."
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


def _plan_of(name: str, rows: list[dict], problems: list[str]) -> Mapping:
    plans = active(rows)
    wanted = " ".join(name.split())
    if found := next((plan for plan in plans if plan["name"] == wanted), None):
        return found
    if plans:
        names = ", ".join(f'"{plan["name"]}"' for plan in plans)
        said = f'There is no followed idea "{cut(wanted, 80)}"; the ideas followed now: {names}.'
    else:
        said = "No idea is followed yet, so there is no paper loss to explain."
    raise RecordedError(" ".join([said, *problems]))


def _again(plan: Mapping, api: TerminalApi) -> tuple[Replay, Recorded]:
    """The rerun, also in the shape of a recorded run."""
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
    return seen, Recorded(row, plan["script"], seen.bars, files, seen.result)


def on_paper(name: str, start: object, end: object, api: TerminalApi) -> OnPaper:
    """The followed idea `name`, run again; RecordedError when there is no loss to explain."""
    try:
        rows, problems = journal().read()
    except JournalError as error:
        raise RecordedError(str(error)) from None
    plan = _plan_of(name, rows, problems)
    began = midnight(plan["start"])
    if any(midnight(given) < began for given in (start, end) if given is not None):
        raise RecordedError(
            f"This idea is followed since {plan['start']}. "
            f"For earlier days ask about run {plan['run']}."
        )
    seen, rec = _again(plan, api)
    if not seen.days:
        raise RecordedError(
            f'"{plan["name"]}" is followed since {plan["start"]}, and no day is completed since.'
        )
    whole = equity_by_bar(rec)
    ts = whole.index.to_numpy()
    base = max(int(ts.searchsorted(began + DAY)) - 1, 0)
    equity = whole.iloc[base : int(ts.searchsorted(rec.bars["ts"].iloc[-2], side="right"))]
    if equity.iloc[-1] > 0 and deepest_fall(equity) is None:
        made = math.prod(1 + ret for ret in paper_returns(rows, plan["follow"])) - 1
        raise RecordedError(
            f'On the newest bars "{plan["name"]}" never closed below an earlier high since '
            f"{plan['start']}, and its paper return so far is {made:+.2%}."
        )
    written = newest_seen(rows, plan["follow"])
    return OnPaper(plan, rec, equity, seen.days, written, tuple(problems))
