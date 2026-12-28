"""The part "Tomorrow" of the daily brief: setups that match now, releases, noted news, what came.

Why it is built this way: the rest of the brief looks back, and the evening question is what to
watch next. A saved rule is the owner's own text, so it runs in the engine under its time limit, as
inner work: no ledger row and no new try, because nothing is tested. The engine reports trades and
not answers, so the script makes one trade, on a flat bar added after the last one, when the rule is
True on the newest completed bar. The rule never gets the added bar.

The calendar is corrected after a release, also its consensus. The scan therefore stores each
release it shows as a line of the chained notes file, and the day after reads what people expected
from there and only the released figure from the calendar. Both stay the texts the feed gave.

The lines on the owner's own notes come from `home/tomorrow_notes.py`.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pandas as pd

from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.follow.book import PROBLEMS, cost_words, error_words
from alpha_terminal.follow.replay import with_flat_bar
from alpha_terminal.home.bars import footer_line, last_completed_day
from alpha_terminal.home.tomorrow_notes import asked_news, ending_calls, open_news
from alpha_terminal.ideas.saved import SETUP_LAB, SavedIdeaError, load_ideas
from alpha_terminal.journal import JournalError
from alpha_terminal.notes.market import class_of
from alpha_terminal.notes.write import RELEASE, journal
from alpha_terminal.research.bars_store import BarsStoreError, rows_or_copy, stored_bars
from alpha_terminal.research.market_lists import in_group
from alpha_terminal.setup_lab.load import load_bars
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import cut, day, fit

# The releases the week widget shows; `KEY_EVENTS` in alpha/widgets/week.js is the same filter.
KEY_EVENTS = re.compile(
    r"FOMC|Fed|Interest Rate|CPI|PCE|Nonfarm|Payrolls|Unemployment Rate|GDP|Retail Sales|PPI",
    re.IGNORECASE,
)
FIGURE = re.compile(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*([%KMB]?)")
MAX_IDEAS = 20
MAX_RELEASES = 12
MAX_DAMAGED = 5  # sentences on damaged lines; `notes()` names all of them
HORIZON = "5"
NAME_CHARS = 60
TITLE_CHARS = 80
FIGURE_CHARS = 20
ERROR_CHARS = 200
IMPORTS = "import numpy as np\nimport pandas as pd\n"
ONE_TRADE_IF_TRUE = """
_seen = rule(df.iloc[:-1].copy())
trades = [{"entry_i": len(df) - 1, "exit_i": len(df) - 1}] if bool(_seen[len(df) - 2]) else []
"""


# --- setups that match now ------------------------------------------------------------------------


def _bars(api: TerminalApi, symbol: str, now: datetime, held: Collection[str]) -> pd.DataFrame:
    if symbol in held:
        with contextlib.suppress(BarsStoreError):
            return stored_bars(symbol)
    return load_bars(symbol, api=api, now=now)


def _matches(idea: Mapping, bars: pd.DataFrame, asset_class: str) -> bool:
    script = f"{IMPORTS}{idea['code']}{ONE_TRADE_IF_TRUE}"
    with call("brief"):
        got = AlphaEngine().run(script, with_flat_bar(bars, asset_class), idea["symbol"], "1d")
    return bool(got.trades)


def _figures(run: int, row: Mapping | None) -> str:
    """What the saved run read after its matches, at 5 bars or else at its first horizon."""
    if row is None:
        return f"Saved run {run} is not in the run ledger."
    horizons = (row.get("readings") or {}).get("horizons") or {}
    # The ledger sorts the keys of `horizons` as text; the options keep the order that was asked.
    asked = (row.get("options") or {}).get("horizons") or list(horizons)
    bars = HORIZON if HORIZON in horizons else str(next(iter(asked), ""))
    read = horizons.get(bars) or {}
    if read.get("mean") is None or read.get("random_mean") is None:
        return f"Saved run {run} keeps no figures."
    return (
        f"Saved run {run}: mean {read['mean']:+z.1%} after {bars} "
        f"{'bar' if bars == '1' else 'bars'}, random dates {read['random_mean']:+z.1%}, "
        f"{cost_words(float(row['costs']['pct']))}."
    )


def _setup_lines(
    api: TerminalApi, last_day: pd.Timestamp, now: datetime, held: Collection[str]
) -> list[str]:
    try:
        ideas = [idea for idea in load_ideas() if idea["kind"] == SETUP_LAB and idea.get("code")]
    except SavedIdeaError as error:
        return [f"Saved setups: {error}"]
    matched: list[str] = []
    errors: list[str] = []
    looked_at = 0
    try:
        runs = {row["run_index"]: row for row in read_rows()} if ideas else {}
    except LedgerError as error:
        runs = None  # a match is worth saying without its figures
        errors.append(f"Saved runs: {error}")
    ideas.sort(key=lambda idea: idea["saved_at"], reverse=True)
    old: dict[str, str] = {}
    for idea in ideas[:MAX_IDEAS]:
        name, symbol = cut(idea["name"], NAME_CHARS), idea["symbol"]
        try:
            bars, asset_class = _bars(api, symbol, now, held), class_of(symbol, api)
            match = _matches(idea, bars, asset_class)
        except PROBLEMS as error:
            errors.append(cut(f"{name} on {symbol}: {error_words(error)}", ERROR_CHARS))
            continue
        looked_at += 1
        newest = day(int(bars["ts"].iloc[-1]))
        expected = last_day.day_of_week < 5 or asset_class == "crypto"
        if expected and newest < f"{last_day:%Y-%m-%d}":
            old[symbol] = newest
        if match:
            said = f"{name} matches on {symbol}. The rule would enter at the next open."
            if runs is not None:
                said += f" {_figures(idea['run'], runs.get(idea['run']))}"
            matched.append(said)
    if looked_at and not matched:
        matched = [f"No saved setup matches on the newest bar ({looked_at} looked at)."]
    lines = matched + errors
    if old:
        dated = ", ".join(f"{symbol} {newest}" for symbol, newest in old.items())
        lines.append(f"Newest bar older than {last_day:%Y-%m-%d}: {dated}.")
    if (more := len(ideas) - MAX_IDEAS) > 0:
        lines.append(
            f"{more} older saved {'setup is' if more == 1 else 'setups are'} not looked at."
        )
    return lines


# --- releases -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Release:
    """One row of the calendar; the three figures are its display texts, None for no figure."""

    id: str
    title: str
    time: datetime
    consensus: str | None
    previous: str | None
    actual: str | None

    def as_line(self) -> dict:
        """What the notes file keeps; the released figure is not known yet."""
        return {
            "type": RELEASE,
            "id": self.id,
            "title": self.title,
            "time": self.time.isoformat(),
            "consensus": self.consensus,
            "previous": self.previous,
        }


def _figure(value: object) -> str | None:
    return None if value is None else cut(value, FIGURE_CHARS) or None


def _calendar(api: TerminalApi, first: pd.Timestamp, last: pd.Timestamp) -> list[Release]:
    """The US releases from the day `first` to the day `last`, and maybe some after it."""
    # A day more: whether `end` holds its own day is the vendor's choice, and the caller cuts.
    end = last + pd.Timedelta(days=1)
    params = {
        "region": "US",
        "start": f"{first:%Y-%m-%d}",
        "end": f"{end:%Y-%m-%d}",
        "order": "asc",
        "limit": 5000,
    }
    return [
        Release(
            id=str(row["id"]),
            title=cut(row.get("event") or "", TITLE_CHARS),
            time=datetime.fromisoformat(row["datetime"]).astimezone(UTC),
            consensus=_figure(row.get("consensus")),
            previous=_figure(row.get("previous")),
            actual=_figure(row.get("actual")),
        )
        for row in api.get("/api/economic-calendar", params)
    ]


def _shown(calendar: Sequence[Release], now: datetime, last: pd.Timestamp) -> tuple[list, int]:
    """The key releases from now to the end of the day `last`, and how many are left out."""
    end = (last + pd.Timedelta(days=1)).tz_localize(UTC)
    inside = [r for r in calendar if now <= r.time < end and KEY_EVENTS.search(r.title)]
    inside.sort(key=lambda r: (r.consensus is None, r.time))
    return inside[:MAX_RELEASES], len(inside[MAX_RELEASES:])


def _release_lines(shown: Sequence[Release], left_out: int) -> list[str]:
    lines = [
        f"{r.time:%a %Y-%m-%d %H:%M} UTC, {r.title}: "
        + (f"consensus {r.consensus}" if r.consensus else "no consensus")
        + (f", previous {r.previous}." if r.previous else ".")
        for r in shown
    ]
    return [*lines, f"{left_out} not shown."] if left_out else lines


def _store(shown: Sequence[Release]) -> None:
    """Keep each release that is new, or whose consensus or time is another one than before."""

    def new(rows: list[dict]) -> list[dict]:
        kept = {row["id"]: row for row in rows if row["type"] == RELEASE}
        # The clock and not the scan's start: the calendar was read minutes later.
        at = clean.clock().astimezone(UTC).isoformat(timespec="seconds")
        lines = [release.as_line() for release in shown]
        return [
            {"at": at, **line}
            for line in lines
            if any(line[key] != kept.get(line["id"], {}).get(key) for key in ("consensus", "time"))
        ]

    journal().add(new)


# --- what came ------------------------------------------------------------------------------------


def _beside(expected: str, came: str) -> str:
    """How two figures compare; empty when one is no number or their units differ."""
    found = [FIGURE.fullmatch(text) for text in (expected, came)]
    if None in found or found[0][2] != found[1][2]:
        return ""
    before, now = (Decimal(figure[1].replace(",", "")) for figure in found)
    return ", as expected" if now == before else ", above" if now > before else ", below"


def _expected_on(rows: Sequence[Mapping], last_day: pd.Timestamp) -> list[Mapping]:
    """The last line stored before each release of the day."""
    last: dict[str, Mapping] = {}
    for row in rows:
        if row["type"] == RELEASE and datetime.fromisoformat(row["at"]) < _time(row):
            last[row["id"]] = row
    return sorted((row for row in last.values() if _time(row).date() == last_day.date()), key=_time)


def _time(row: Mapping) -> datetime:
    return datetime.fromisoformat(row["time"])


def _came_lines(expected: Sequence[Mapping], calendar: Sequence[Release]) -> list[str]:
    actuals = {release.id: release.actual for release in calendar}
    lines = []
    for row in expected:
        consensus, actual = row["consensus"], actuals.get(row["id"])
        said = f"expected {consensus}" if consensus else "no consensus"
        said += f", came {actual}" if actual else ", no figure yet"
        lines.append(
            f"{row['title']}: {said}{_beside(consensus, actual) if consensus and actual else ''}."
        )
    return lines


# --- the part -------------------------------------------------------------------------------------


def _next_weekday(last_day: pd.Timestamp) -> pd.Timestamp:
    return last_day + pd.offsets.BDay(1)


def _notes_rows() -> tuple[list[dict], list[str]]:
    """The lines of the notes file, and the sentences on what is wrong with it."""
    try:
        rows, problems = journal().read()
    except JournalError as error:
        return [], [str(error)]
    if (more := len(problems) - MAX_DAMAGED) > 0:
        problems = [*problems[:MAX_DAMAGED], f"{more} more problems: print notes() to see them."]
    return rows, problems


def tomorrow_lines(api: TerminalApi, now: datetime, *, store: bool = False) -> list[str]:
    """The lines of the part, none when there is nothing to say; only the scan asks to store."""
    return _lines_and_news(api, now, store=store)[0]


def _lines_and_news(api: TerminalApi, now: datetime, *, store: bool) -> tuple[list[str], list[str]]:
    """The lines of the part, and those among them that a short text leaves out first."""
    last_day = last_completed_day(now)
    after = _next_weekday(last_day)
    # A small stock's file can be a week old, and these lines need its newest bar: read it fresh.
    held = {row["symbol"] for row in in_group(rows_or_copy()[0])}
    ahead = _setup_lines(api, last_day, now, held)
    rows, problems = _notes_rows()
    came: list[str] = []
    try:
        calendar = _calendar(api, last_day, after)
    except (TerminalApiError, httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        ahead.append(f"Releases: the calendar cannot be read. {error_words(error)}")
    else:
        shown, left_out = _shown(calendar, now, after)
        ahead += _release_lines(shown, left_out)
        came = _came_lines(_expected_on(rows, last_day), calendar)
        if store and shown:
            try:
                _store(shown)
            except JournalError as error:
                problems = list(dict.fromkeys([*problems, str(error)]))

    def read(symbol: str) -> pd.DataFrame:
        return _bars(api, symbol, now, held)

    news, more_news = open_news(rows, now, last_day, after)
    ahead += [*ending_calls(rows, last_day, read), *news, *more_news]
    asked = asked_news(rows, last_day, read)
    if ahead:
        ahead = [f"Tomorrow ({after:%A %Y-%m-%d}, UTC).", *ahead]
    if came:
        came = [f"What came on {last_day:%A %Y-%m-%d} (UTC).", *came]
    if asked:
        asked = ["News you noted whose day has come (UTC).", *asked]
    return [*ahead, *asked, *came, *problems], news


def tomorrow(*, api: TerminalApi | None = None) -> str:
    """The same part as a text to print; it stores nothing."""
    now = clean.clock()
    last_day = last_completed_day(now)
    client = api or TerminalApi()
    try:
        lines, news = _lines_and_news(client, now, store=False)
    finally:
        if api is None:
            client.close()
    if not lines:
        after = _next_weekday(last_day)
        lines = [
            f"Tomorrow ({after:%A %Y-%m-%d}, UTC): no saved setup and no key US release, no noted "
            "news for these days and no call that ends with the next bar."
        ]

    def left_out(count: int) -> str:
        words = "line is" if count == 1 else "lines are"
        return f"{count} more {words} not shown." if count else ""

    # `fit` takes from the end, so the open news stands there until the lines are drawn in order.
    ordered = sorted(enumerate(lines), key=lambda item: item[1] in news)
    return fit(
        [],
        ordered,
        [footer_line(last_day)],
        left_out=left_out,
        draw=lambda shown: [line for _, line in sorted(shown)],
    )
