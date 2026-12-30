"""What kind of trouble a followed idea has, with the false alarms of a daily look stated.

`health("Turn of the month on SPY")` prints four lines, always the same four: the data, the costs
and fills, the exposure and the market, the result. Each begins with `Nothing unusual`,
`Unusual since <day>`, `Unusual in an earlier watch, since <day>` or `Unknown`.
Prompt for the assistant: "Is my followed idea still healthy?"

Why it is built this way: an idea is looked at every day, and luck alone soon crosses a range that
was made for one day. So the limits come from `engine/watch.py`: the test's own days are redrawn in
blocks, each redrawn stretch is watched every day exactly as this follow is, and the limits are set
so that 5 in 100 stretches reach any of them on any day. They use the days before the follow alone,
so they stay the same for the whole follow and a later day never moves an earlier finding.
A watch holds 250 days and the next begins at 0, because the 5 in 100 are those of one watch. So
each watch is worked out again, and what an earlier one found stays in its line.

A day that is missing is unknown: the text never says that nothing is unusual for a day it has not
seen.
Days missing after the newest paper day make all four lines unknown; a day missing inside the
follow makes the data line unknown, because the other three measure the days that did come.

It is a reading of what is recorded. It measures no new idea, so it writes no ledger row and adds
no try; it writes nothing in the journal, and the follow goes on whatever it says.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine import clean
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.loss_parts import midnight
from alpha_terminal.engine.recorded import SURVIVORS, Recorded, RecordedError, said_of
from alpha_terminal.engine.run_series import (
    equity_by_bar,
    market_by_bar,
    returns_by_bar,
    side_by_bar,
)
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.watch import (
    LOOKS,
    RATE,
    Limits,
    days_of_watch,
    limits,
    watch,
    watch_number,
)
from alpha_terminal.follow.book import cost_words
from alpha_terminal.follow.losing import PaperRun, followed_run
from alpha_terminal.follow.missing import missing_days, named, no_bar_inside, no_paper_day
from alpha_terminal.follow.show import FEW_DAYS, usual_range
from alpha_terminal.markets.bars import gaps_and_jumps
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import Reading, cut, fit

# Each measure: a column of `_table`, and the side on which a drift counts.
MEASURES = {
    "result": ("ret", -1),
    "more": ("held", 1),
    "less": ("held", -1),
    "wild": ("move", 1),
    "costs": ("cost", 1),
}
DRIFTS = {
    "result": "the result lies below the test's average",
    "more": "more days in the market than in the test",
    "less": "fewer days in the market than in the test",
    "wild": "larger daily moves of the market than in the test",
    "costs": "higher costs than in the test",
}
MIN_BLOCK = 20
SAME = 1e-9  # a smaller difference is rounding
MAX_TEXT = 2500
CALM = "Nothing unusual"
UNKNOWN = "Unknown"
_FALSE_ALARMS = (
    f"These limits are for a whole watch of {LOOKS} daily looks, not for one day. About 5 in 100 "
    "ideas that did not change reach at least one of them in that time."
)
_CHECKED = (
    " In checks with new made-up days it was nearer 10 in 100, because the test's own average is "
    "only an estimate. A quiet line is weak news too: made-up ideas that turned from a small gain "
    "to a small loss were noticed in about 1 of 3 watches."
)
_NOT_CHANGED = "Paper only. Nothing was stopped or changed."


def _false_alarms(watches: int, checked: str) -> str:
    """How often luck alone reaches a limit; from the second watch on also over all of them."""
    if watches == 1:
        return _FALSE_ALARMS + checked
    return (
        f"{_FALSE_ALARMS}{checked} Each watch of {LOOKS} days has its own 5 in 100, so over "
        f"{watches} watches about {100 * (1 - (1 - RATE) ** watches):.0f} in 100 unchanged ideas "
        "had an alarm at least once."
    )


@dataclass(frozen=True)
class Line:
    """One of the four lines: the first day of a finding, or `None`, and the figures behind it."""

    name: str
    first: str | None  # YYYY-MM-DD of the first unusual day
    known: bool  # False when no limit could be made for it, or a day inside the follow is missing
    said: str
    earlier: bool = False  # True when `first` lies in a watch before the present one

    def text(self, last: str, missing: Sequence[str]) -> str:
        since = f"{'in an earlier watch, ' if self.earlier else ''}since {self.first}"
        if missing:
            found = f"unusual {since}. " if self.first else ""
            return f"Unknown since {missing[0]}: {self.name}. Up to {last}: {found}{self.said}"
        word = CALM if self.known else UNKNOWN
        return f"{f'Unusual {since}' if self.first else word}: {self.name}. {self.said}"


def _costs_by_bar(rec: Recorded) -> pd.Series:
    """The commission of the orders on each bar, as a share of the account at the bar before."""
    paid = pd.Series(0.0, index=rec.bars["ts"].to_numpy())
    for t in rec.result["trades"]:
        for ts, price in ((t["entry_ts"], t["entry_price"]), (t["exit_ts"], t["exit_price"])):
            paid[ts] += rec.cost_pct / 100 * price * t["qty"]
    before = equity_by_bar(rec).reindex(paid.index).ffill().shift(1)
    return paid / before


def _table(paper: PaperRun) -> pd.DataFrame:
    """One row a bar after the first: return, side held, move of the market, cost.

    The added bar at the end is among them; the test ends at the start and the follow takes the days
    of the journal, so neither reads it.
    """
    rec = paper.rec
    return pd.DataFrame(
        {
            "ret": returns_by_bar(rec),
            "held": side_by_bar(rec).abs(),
            "move": market_by_bar(rec).abs(),
            "cost": _costs_by_bar(rec),
        }
    ).iloc[1:]


def _paper_days(paper: PaperRun, table: pd.DataFrame) -> pd.DataFrame:
    """The days of the journal, with the returns of the paper account: they are the record."""
    noted = pd.Series({midnight(on): ret for on, ret in paper.account.returns.items()})
    # A bar that the source took away later was a day without a position (`GONE` in `book.py`).
    now = table.reindex(noted.index).fillna(0.0).assign(ret=noted)
    return now.set_axis(pd.to_datetime(now.index, unit="s"))


def _start(paper: PaperRun) -> int:
    return midnight(paper.plan["start"])


def _block(paper: PaperRun, bars_before: int) -> float:
    """Twice the usual time in a trade, counted up to the start, so no later day moves it."""
    ts, start = paper.rec.bars["ts"].to_numpy(), _start(paper)
    held = [
        np.searchsorted(ts, min(t["exit_ts"], start)) - np.searchsorted(ts, t["entry_ts"])
        for t in paper.rec.result["trades"]
        if t["entry_ts"] <= start
    ]
    usual = 2 * float(np.mean(held)) if held else 0.0
    return min(max(MIN_BLOCK, usual), bars_before / 4)


def _data_line(paper: PaperRun, last: str, inside: Sequence[str]) -> Line:
    changed, errors = (
        [row for row in paper.rows if row["type"] == kind] for kind in ("changed", "error")
    )
    bars = paper.rec.bars
    bars = bars[bars["ts"].between(_start(paper), midnight(last))]
    trades = [(t["entry_ts"], t["exit_ts"]) for t in paper.rec.result["trades"]]
    _, sentences = data_flags(bars, trades)
    gaps, jumps = gaps_and_jumps(bars.set_axis(pd.to_datetime(bars["ts"], unit="s")))
    # The day on which each was first known: a gap ends, and the journal notes, on a later day.
    days = [f"{jump.day:%Y-%m-%d}" for jump in jumps]
    days += [f"{gap.day + pd.Timedelta(days=gap.size):%Y-%m-%d}" for gap in gaps]
    days += [line["at"][:10] for line in (*changed, *errors)]
    said = []
    if past := {line["day"] for line in changed}:
        said.append(f"Past days with another value now: {len(past)}, newest {max(past)}.")
    if errors:
        newest = max(line["at"][:10] for line in errors)
        said.append(f"Scans that ended with an error: {len(errors)}, newest {newest}.")
    said += sentences
    calm = "No changed day, no error, no jump and no gap since the start."
    if inside:
        calm = "No changed day, no error and no jump since the start."
        said = [*(said or [calm]), f"Days without a bar: {named(inside)}."]
    return Line("data", min(days, default=None), not inside, " ".join(said) or calm)


def _fills(paper: PaperRun, inside: tuple[int, int]) -> tuple[float | None, float | None]:
    """For the trades that began in a span: the mean commission of the ended ones, in percent of
    the account, and the mean distance of the entry from the close before it, in percent."""
    rec, (first, last) = paper.rec, inside
    close = pd.Series(rec.bars["close"].to_numpy(), index=rec.bars["ts"].to_numpy())
    before, equity = close.shift(1), equity_by_bar(rec).reindex(close.index).ffill()
    paid, far = [], []
    for t in rec.result["trades"]:
        if not first < t["entry_ts"] <= last:
            continue
        if before[t["entry_ts"]] > 0:
            far.append(abs(t["entry_price"] / before[t["entry_ts"]] - 1) * 100)
        if t["exit_ts"] <= last:
            traded = (t["entry_price"] + t["exit_price"]) * t["qty"]
            account = equity.shift(1).get(t["entry_ts"])
            if account and account > 0:
                paid.append(rec.cost_pct * traded / account)
    return _mean(paid), _mean(far)


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _beside(now: float | None, test: float | None) -> str:
    shown = ["none yet" if v is None else f"{v:.2f}%" for v in (now, test)]
    return f"{shown[0]} (test {shown[1]})"


def _first_days(
    past: pd.DataFrame, now: pd.DataFrame, found: Limits, number: int
) -> dict[str, pd.Timestamp]:
    """The first unusual day of each measure in watch `number`, NaT for none.

    A measure that never varied in the test has no limit. An idea that was in the market on every
    day of its test and then stays out is no quiet line, so the first day that differs counts.
    """
    first = watch(now, MEASURES, found, number)["first"].to_dict()
    this_watch = days_of_watch(now, number)
    for name, (column, sign) in MEASURES.items():
        if name not in first:
            off = sign * (this_watch[column] - past[column].mean()) > SAME
            if off.any():
                first[name] = off.idxmax()
    return first


def _measured(
    name: str,
    measures: Sequence[str],
    said: str,
    seen: Sequence[dict[str, pd.Timestamp]],
    began: str,
) -> Line:
    """A line that rests on limits: the first unusual day over its measures, in the newest watch
    that has one. `seen` holds the first days of each watch, the present one first and none without
    limits; `began` is the first day of the present watch."""
    if not seen:
        return Line(name, None, False, f"{said} No limit: the test has too few bars.")
    unusual = [[m for m in measures if not pd.isna(one.get(m, pd.NaT))] for one in seen]
    place = next((place for place, over in enumerate(unusual) if over), 0)
    over, made = unusual[place], [measure for measure in measures if measure in seen[place]]
    first = min((f"{seen[place][m]:%Y-%m-%d}" for m in over), default=None)
    if place:
        said = f"The present watch began at 0 on {began} and has reached no limit so far. {said}"
    if over:
        said = f"{'; '.join(DRIFTS[m] for m in over)}. {said}"
        said = said[:1].upper() + said[1:]
    if not made:
        said += " No limit: this did not vary in the test."
    return Line(name, first, bool(made), said, earlier=place > 0)


def _usual(paper: PaperRun, days: int) -> str:
    """The sentence on the range that `followed()` prints for as many days."""
    try:
        usual = usual_range(load_result(paper.plan["result_sha256"] or "")["returns"], days)
    except RunStoreError as error:
        return f"The test's own range: not computed. {error}"
    if usual is None:
        return "The test's own range: not computed; it has fewer than two returns."
    return (
        f"Stretches of {days} days from the test gave {usual[0]:+.1%} to {usual[1]:+.1%} "
        "(5th to 95th percentile)."
    )


def _lines(
    paper: PaperRun,
    past: pd.DataFrame,
    now: pd.DataFrame,
    found: Limits | None,
    inside: Sequence[str],
) -> list[Line]:
    last = f"{now.index[-1]:%Y-%m-%d}"
    present = watch_number(len(now))
    began = f"{days_of_watch(now, present).index[0]:%Y-%m-%d}"
    numbers = range(present, 0, -1) if found is not None else ()
    seen = [_first_days(past, now, found, number) for number in numbers]
    paid, far = _fills(paper, (_start(paper), midnight(last)))
    paid_test, far_test = _fills(paper, (0, _start(paper)))
    costs = (
        f"Commission a trade, of the account: {_beside(paid, paid_test)}. Entry price from the "
        f"close before: {_beside(far, far_test)}. The paper account fills every order. Whether "
        "you could have had the price is not known here."
    )
    market = (
        f"Days in the market: {now['held'].mean():.0%} (test {past['held'].mean():.0%}). The "
        f"market's mean daily move: {_beside(now['move'].mean() * 100, past['move'].mean() * 100)}."
    )
    result = f"Paper return so far {paper.made:+.1%}. {_usual(paper, len(now))}"
    return [
        _data_line(paper, last, inside),
        _measured("costs and fills", ("costs",), costs, seen, began),
        _measured("exposure and market", ("more", "less", "wild"), market, seen, began),
        _measured("result", ("result",), result, seen, began),
    ]


def _text(paper: PaperRun) -> Reading:
    plan, rec, days = paper.plan, paper.rec, paper.account.returns
    last, who = max(days, default=plan["start"]), f'"{cut(plan["name"], 80)}"'
    missing = missing_days(paper, clean.clock())
    after, inside = [on for on in missing if on > last], [on for on in missing if on < last]
    lines = [no_paper_day(last, after)] if after else []
    if not days:
        lines = lines or ["The first paper day is the next completed day."]
        return Reading(f"{who} has no paper day yet. {lines[0]}", {"missing": missing})
    table, start = _table(paper), _start(paper)
    past, now = table[table.index <= start].dropna(), _paper_days(paper, table)
    seed = f"follow-health:{plan['idea']}:{plan['start']}"
    found = limits(past, MEASURES, block=_block(paper, len(past)), seed_text=seed)
    four, count = _lines(paper, past, now, found, inside), len(now)
    lines += [
        *([no_bar_inside(inside)] if inside else []),
        f"{who}: {plan['symbol']} 1d, run {plan['run']}, followed since {plan['start']}, "
        f"{cost_words(rec.cost_pct)}. "
        f"Day {(count - 1) % LOOKS + 1} of watch {watch_number(count)}.",
        *said_of(rec.row),
        *(line.text(last, after) for line in four),
    ]
    if count < FEW_DAYS:
        followed = "1 day is" if count == 1 else f"{count} days are"
        lines.append(f"Only {followed} followed. That says little.")
    # What an earlier watch found goes before how the limits were checked, when both do not fit.
    for checked in (_CHECKED, ""):
        alarms = [_false_alarms(watch_number(count), checked)] if found is not None else []
        text = fit(
            [*lines, *alarms],
            paper.problems,
            [SURVIVORS, _NOT_CHANGED],
            left_out=lambda n: f"Lines of the journal with a problem, not shown: {n}." if n else "",
            limit=MAX_TEXT,
        )
        if len(text) < MAX_TEXT:
            break
    data = {
        "lines": {line.name: line for line in four},
        "limits": found,
        "missing": missing,
        "days": now,
    }
    return Reading(text, data)


def health(name: str, *, api: TerminalApi | None = None) -> Reading:
    """The four lines for the followed idea `name`; it changes nothing. `api` is for tests."""
    client = api or TerminalApi()
    try:
        return _text(followed_run(name, client))
    except RecordedError as problem:
        return Reading(str(problem), {})
    finally:
        if api is None:
            client.close()
