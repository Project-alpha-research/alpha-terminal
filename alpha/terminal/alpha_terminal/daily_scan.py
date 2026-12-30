"""`alpha-terminal scan`: put the Home board and the tables it reads on the running terminal.

Why it is built this way: one command makes the board current first (`seed_home`), then writes
each table, so the board never draws tables its own version does not know. Later orders add bars
and readings as further steps of `scan`. A table is stamped with the last completed UTC day, since
the day still forming is never read. Readings are plain functions in `READINGS`, so a later order
adds one without touching the scan; each gets the panel and the full tables earlier readings made,
and only the last `TABLE_ROWS` rows of each are written, so a table stays small enough to draw.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

from alpha_terminal.engine.ledger import LedgerError
from alpha_terminal.engine.runs_table import write_runs_table
from alpha_terminal.follow import update_follows
from alpha_terminal.follow.book import PROBLEMS, error_words
from alpha_terminal.follow.table import write_follows_table
from alpha_terminal.home import momentum, small_charts, things, trend, volatility
from alpha_terminal.home.breadth import write_breadth
from alpha_terminal.home.brief import brief_pairs, write_daily_brief
from alpha_terminal.home.brief_page import write_page
from alpha_terminal.home.matches import read_matches
from alpha_terminal.home.matches_table import write_matches_table
from alpha_terminal.home.momentum import momentum_tables
from alpha_terminal.home.notify import tell
from alpha_terminal.home.repeat import repeat_oldest
from alpha_terminal.home.seed import SeedError, SeedResult, seed_home
from alpha_terminal.home.small_charts import small_chart_tables
from alpha_terminal.home.template import seed_layout
from alpha_terminal.home.things import things_tables
from alpha_terminal.home.tomorrow import Setups, tomorrow_lines
from alpha_terminal.home.trend import trend_tables
from alpha_terminal.home.volatility import volatility_tables
from alpha_terminal.ideas.saved import SavedIdeaError
from alpha_terminal.journal import JournalError
from alpha_terminal.kept.headlines import keep_headlines
from alpha_terminal.kept.store import keep_rows, rows_to_keep
from alpha_terminal.lab import LabError
from alpha_terminal.learn import write_cards, write_pages
from alpha_terminal.markets.bars import (
    MIN_BARS,
    SHORT,
    CleanBars,
    Pacer,
    Panel,
    build_panel,
    clean_daily_bars,
    count_slow,
    fetch_daily_bars,
    last_completed_day,
)
from alpha_terminal.markets.tables import TableError, TableReceipt, write_table
from alpha_terminal.markets.universe import Market, build_universe, universe_table
from alpha_terminal.notes.score import score_notes
from alpha_terminal.reports.market_pages import write_market_pages
from alpha_terminal.reports.write import ReportError, write_reports
from alpha_terminal.research import agent_best
from alpha_terminal.research.bars_store import library_frame, refresh
from alpha_terminal.research.refresh_summary import RefreshSummary
from alpha_terminal.research.universe import research_markets, screener_answer
from alpha_terminal.shapes import unusual, unusual_tables
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

# A reading gets the panel and the full-history tables the readings before it returned.
Reading = Callable[[Panel, Mapping[str, pd.DataFrame]], dict[str, pd.DataFrame]]
# `things_tables` stays last: it reads the tables the readings before it made.
READINGS: list[Reading] = [
    trend_tables,
    momentum_tables,
    volatility_tables,
    unusual_tables,
    small_chart_tables,
    things_tables,
]
TITLES: dict[str, str] = {
    name: title
    for module in (trend, momentum, volatility, unusual, small_charts, things)
    for name, title in module.TITLES.items()
}
# The board draws recent rows; readings compute on the full history before they are cut.
TABLE_ROWS = 500


class ScanError(RuntimeError):
    """The scan has nothing to read."""


@dataclass
class ScanReport:
    seed: SeedResult | None  # None when the board could not be added; `unwritten` says why
    markets: int
    tables: dict[str, TableReceipt]
    skipped: list[str]
    findings: dict[str, int]
    unwritten: list[str] = field(default_factory=list)
    brief_id: str | None = None
    library: RefreshSummary | None = None


def _read_bars(
    api: TerminalApi,
    markets: tuple[Market, ...],
    now: datetime,
    pacer: Pacer,
) -> tuple[dict[Market, CleanBars], list[str]]:
    cleaned: dict[Market, CleanBars] = {}
    skipped: list[str] = []
    slow = 0
    for market in markets:
        try:
            raw = fetch_daily_bars(api, market.symbol, pacer)
        except TerminalApiError as error:
            slow = count_slow(error, slow)
            skipped.append(f"{market.symbol}: LSE gave no daily bars ({error}); left out.")
            continue
        slow = 0
        cleaned[market] = clean_daily_bars(raw, market.asset_class, now)
    return cleaned, skipped


def _write_data_check(
    api: TerminalApi, cleaned: Mapping[Market, CleanBars], day: pd.Timestamp
) -> TableReceipt:
    """One column a market; the value is the code of what was wrong with its bars."""
    codes = {m.symbol: float(c.findings) for m, c in cleaned.items()}
    check = pd.DataFrame([codes], index=pd.DatetimeIndex([day]))
    return write_table(api, "alpha_data_check", check, title="Home: data check")


def _write_short_history(
    api: TerminalApi, short: Mapping[str, int], day: pd.Timestamp
) -> TableReceipt:
    """How many bars each market with too few has; `needed` alone when there is none.

    Written in every scan, so a market that has its bars now does not stay on an old list.
    """
    counts = {**short, "needed": MIN_BARS}
    table = pd.DataFrame([counts], index=pd.DatetimeIndex([day]))
    return write_table(api, "alpha_short_history", table, title="Home: markets with too few bars")


def _write_readings(
    api: TerminalApi, panel: Panel
) -> tuple[dict[str, pd.DataFrame], dict[str, TableReceipt], list[str]]:
    """The full tables, the receipts of those written, and a sentence for each that was not."""
    done: dict[str, pd.DataFrame] = {}
    tables: dict[str, TableReceipt] = {}
    notes: list[str] = []
    for reading in READINGS:
        try:
            made = reading(panel, done)
        except LabError as error:
            # Only the unusual shapes ask the lab; a computer without it still gets the rest.
            notes.append(f"Unusual shapes: tables not written. {error}")
            continue
        done.update(made)
        for name, frame in made.items():
            recent = frame.tail(TABLE_ROWS)
            if not recent.notna().any().any():
                # A short history gives no ranks or flags yet; a table of nothing cannot be stored.
                notes.append(f"{name}: no market has enough history yet; table not written.")
                continue
            tables[name] = write_table(api, name, recent, title=TITLES.get(name, ""))
    return done, tables, notes


def _fill_library(
    api: TerminalApi,
    home: tuple[Market, ...],
    known: Mapping[Market, CleanBars],
    now: datetime,
    pacer: Pacer,
) -> tuple[RefreshSummary | None, list[str]]:
    """Keep the screener's day, the headlines and the research bars; leave Home the row it draws."""
    notes: list[str] = []
    try:
        answer, notes = screener_answer(api)
        # Not the scan's `now`: the answer comes minutes later, and a value has to carry the time
        # it was known, not an earlier one.
        received = datetime.now(UTC)
        markets, more = research_markets(api, home, answer)
        if notes:
            notes = [f"{notes[0]} Nothing was kept from the screener in this scan."]
        else:
            notes = keep_rows(answer, markets, received)
        notes += more
        notes += keep_headlines(api, rows_to_keep(answer, markets), datetime.now(UTC))
        summary = refresh(api, markets, pacer, today=now.astimezone(UTC).date(), known=known)
    except TerminalApiError as error:
        return None, [*notes, str(error)]  # the Home tables are written and stay
    notes += summary.notes()[1:]
    frame = library_frame()
    if frame is not None:
        try:
            write_table(api, "alpha_bars_library", frame, title="Bars library")
        except TableError as error:
            notes.append(str(error))
    return summary, notes


def _write_research(api: TerminalApi) -> list[str]:
    """The table and the pages of the run ledger; a sentence for each that could not be written."""
    # The pages read the same ledger, so a damaged ledger is said once, by the runs table's note.
    notes: list[str] = []
    ledger_usable = True
    try:
        write_runs_table(api)
    except (TableError, LedgerError) as error:
        notes.append(f"Research runs: table not written. {error}")
        ledger_usable = not isinstance(error, LedgerError)
    if ledger_usable:
        try:
            write_reports(api)
        except ReportError as error:
            notes.append(f"Report pages: not written. {error}")
        notes += write_market_pages(api).notes
    return notes


def _follow(api: TerminalApi, pacer: Pacer, hunt: bool) -> list[str]:
    """The new days of the followed ideas, those of the edge hunt or the others, for Home too."""
    notes = update_follows(api, pacer, hunt)
    try:
        write_follows_table(api)
    except JournalError:
        pass  # `update_follows` has just said it
    except TableError as error:
        notes.append(f"Followed ideas: table not written. {error}")
    return notes


def _saved_setups(
    api: TerminalApi, day: pd.Timestamp, now: datetime
) -> tuple[Setups | None, list[str]]:
    """Run each saved setup's rule once, for Home and for the brief; None when none can be read."""
    try:
        setups = read_matches(api, day, now)
    except SavedIdeaError as error:
        return None, [f"Saved setups: not looked at. {error}"]
    try:
        write_matches_table(api, *setups)
    except TableError as error:
        return setups, [f"Matches today: table not written. {error}"]
    return setups, []


def _write_brief(
    api: TerminalApi,
    done: Mapping[str, pd.DataFrame],
    findings: Mapping[str, int],
    now: datetime,
    setups: Setups | None,
    short: Mapping[str, int],
) -> tuple[str | None, list[str]]:
    """The id of the day's Notebook page, and a sentence for each part that was not written.

    The same lines go into the file for a phone; neither of the two needs the other.
    """
    notes: list[str] = []
    ahead: list[str] = []
    try:
        ahead = tomorrow_lines(api, now, store=True, setups=setups)
    except PROBLEMS as error:
        notes.append(
            f"Daily brief: written without the part Next trading day. {error_words(error)}"
        )
    day = last_completed_day(now)
    agent, more = agent_best.brief_part(day)
    notes += more
    try:
        write_page(brief_pairs(done, findings, day, ahead, agent, short), day)
    except OSError as error:
        notes.append(f"Brief for the phone: file not written, or an old file not removed. {error}")
    try:
        page = write_daily_brief(api, done, findings, day, ahead, agent, short)
    except ReportError as error:
        return None, [*notes, f"Daily brief: not written. {error}"]
    return page, [*notes, *(agent_best.told(day) if agent else [])]


def _write_learn(api: TerminalApi) -> list[str]:
    """Bring the pages of the folder `Learn` up to date; a failure is one note and stops nothing."""
    try:
        write_cards(api)
        return [f"Learn pages: {problem}" for problem in write_pages(api)]
    except (ReportError, TerminalApiError, httpx.HTTPError) as error:
        return [f"Learn pages: not written. {error}"]


def scan(
    api: TerminalApi,
    *,
    now: datetime | None = None,
    state: Path | None = None,
    pacer: Pacer | None = None,
    brief: bool = True,
    library: bool = False,
    notify: bool = False,
) -> ScanReport:
    seed, notes = None, []
    try:
        seed = seed_home(api, state)
    except SeedError as error:
        notes.append(str(error))  # the owner's boards are full; the tables and the news go on
    notes += seed_layout(api, state)
    universe = build_universe(api)
    if not universe.markets:
        raise ScanError("No market to read: your watchlist and the default list are empty.")
    now = now if now is not None else datetime.now(UTC)
    day = last_completed_day(now)
    tables = {
        "alpha_universe": write_table(
            api,
            "alpha_universe",
            universe_table(universe.markets, day),
            title="Home: markets read",
        )
    }
    pacer = pacer or Pacer()  # one count of calls for the Home bars and the library
    cleaned, skipped = _read_bars(api, universe.markets, now, pacer)
    if not cleaned:
        raise ScanError("LSE gave no daily bars for any market. Check the terminal's data key.")
    tables["alpha_data_check"] = _write_data_check(api, cleaned, day)
    short = {m.symbol: len(c.frame) for m, c in cleaned.items() if c.findings & SHORT}
    tables["alpha_short_history"] = _write_short_history(api, short, day)
    done, written, more = _write_readings(api, build_panel(cleaned))
    tables |= written
    notes += more
    notes += _write_research(api)
    # After the Home tables: a slow script of an idea must not hold them back.
    notes += _follow(api, pacer, hunt=False) + repeat_oldest(api, pacer)
    summary = None
    if library:
        summary, more = _fill_library(api, universe.markets, cleaned, now, pacer)
        notes += more
        if summary is not None:
            notes += write_breadth(api, TABLE_ROWS)
        # Both read the bars that were just stored. What is wrong with the journal is said once.
        notes += [note for note in _follow(api, pacer, hunt=True) if note not in notes]
        notes += score_notes(api, pacer, now)
    setups, more = _saved_setups(api, day, now)  # after the library, which holds the newest bars
    notes += more
    if brief:  # `--no-brief` asks for no page of ours beside the reports
        notes += _write_learn(api)
    # Written last: the page is a record of the tables above, so it never holds a half-made scan.
    findings = {m.symbol: c.findings for m, c in cleaned.items() if c.findings}
    brief_id = None
    if brief and done:
        brief_id, more = _write_brief(api, done, findings, now, setups, short)
        notes += more
    if notify:
        found, left_out = setups or ([], 0)
        notes += tell(found, day, left_out)
    return ScanReport(
        seed=seed,
        markets=len(universe.markets),
        tables=tables,
        skipped=[*universe.skipped, *skipped],
        findings=findings,
        unwritten=notes,
        brief_id=brief_id,
        library=summary,
    )
