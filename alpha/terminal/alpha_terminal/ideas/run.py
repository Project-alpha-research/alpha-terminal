"""Run one idea by its id: in full, or in several versions and on several markets side by side.

Why it is built this way: a record with a `[run]` table holds code for a tool that already exists
(Setup Lab, the panel reading or the sweep), so this module only hands the code over. The tool
writes the ledger row; here we note which run belongs to which idea (`tried.py`), because the ledger
does not know the library. Several versions or markets of a setup are several calls of the same
Setup Lab, and one table takes a line from each, so a line can never differ from the full text of
that run. `since` changes the bars, to the long files of this computer, and `group` the reach, to a
whole class of the bars library; both go to calls that exist, so the engine and the counting of
tries stay the same. A past study of the owner on the same topic is said first and refuses nothing.
"""

from __future__ import annotations

import contextlib
import functools
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from time import monotonic

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError

from alpha_terminal.engine.clean import contracts_note, dividend_note
from alpha_terminal.engine.moved_names import with_new_names
from alpha_terminal.ideas import episodes, outside
from alpha_terminal.ideas.library import DATA_NOTE, LibraryError, Record, Run, find_record
from alpha_terminal.ideas.run_asked import Asked, no_market, not_possible
from alpha_terminal.ideas.run_table import (
    Table,
    bar_fault_lines,
    cell_lines,
    lookahead_lines,
    names_of,
    repeat_lines,
    table_text,
)
from alpha_terminal.ideas.run_text import Answer, whole_text
from alpha_terminal.ideas.setup_notes import few_matches, filter_lines, in_order_of_size
from alpha_terminal.ideas.shelf import load_shelf, studied_lines, study_line
from alpha_terminal.ideas.tried import IdeaNotesError, note_runs
from alpha_terminal.ideas.way_on import way_on
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long
from alpha_terminal.long_test import long_test
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.research.coins import load_coin
from alpha_terminal.research.panel_test import PanelTestError, panel_test
from alpha_terminal.setup_lab import SetupLabError, load_bars, setup_lab, setup_many
from alpha_terminal.setup_lab.load import MyData, from_file, line_of, offer
from alpha_terminal.setup_lab.many_report import WIDE
from alpha_terminal.setup_lab.report import costs_line
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import cut, day

DEFAULT_HORIZON = 5
TABLE_HORIZONS = (5, 20)
TABLE_LINES = 12
REASON = 200  # characters of an error that a rule raised
MANY_SECONDS = 500  # of `setup_many`: it still has to work out its answer after the reading
LONG_BARS = "Bars: files on this computer (Yahoo Finance, regular trading hours)"
RANKS_MANY = (
    "This idea ranks many stocks, and the long files hold only 29 names. "
    "It ran on the bars library.\n"
)
ERRORS = (
    SetupLabError,
    PanelTestError,
    BarsStoreError,
    TerminalApiError,
    LocalDataError,
    BacktestError,
)


def _function(run: Run, name: str):
    space: dict = {"pd": pd, "np": np}
    exec(compile(with_new_names(run.code), "<idea>", "exec"), space)
    return space[name]


def _rule(run: Run, version) -> Callable:
    rule = _function(run, "rule")
    return rule if version is None else functools.partial(rule, version=version)


def _setup(run: Run, bars: pd.DataFrame, symbol: str, version, horizons: Sequence[int] | None):
    more = {} if horizons is None else {"horizons": horizons}
    return setup_lab(bars, _rule(run, version), symbol=symbol, warmup=run.warmup, **more)


def _under(run: Run, looks: Sequence[tuple[str, pd.DataFrame, Mapping]]) -> list[str]:
    """What stands under a setup: `looks` holds the name, the bars and the data of each run."""
    reach = outside.sentences(run.code, [(bars, data) for _, bars, data in looks])
    return [*reach, *episodes.of_setup(run, looks)]


# --- the long files --------------------------------------------------------------------------


def plain_names(markets: Sequence[str]) -> list[str]:
    """The plain names, so that the tries are counted where the long test counts them."""
    return list(dict.fromkeys(name.upper().removesuffix("_LONG") for name in markets))


def _long_bars(symbol: str, since: str) -> pd.DataFrame:
    """The long file from `since` on, prices alone: Setup Lab books no dividends and says so."""
    bars = load_long(symbol)
    kept = bars[bars["ts"] >= pd.Timestamp(since).timestamp()].drop(columns="dividend")
    if kept.empty:
        last = day(bars["ts"].iloc[-1])
        raise LocalDataError(f"There are no bars of {symbol} from {since} on. The last is {last}.")
    kept = kept.reset_index(drop=True)
    kept.attrs = {"note": LONG_BARS}  # the file's own note names the days before the cut
    return kept


# --- the short table -------------------------------------------------------------------------


def _make_runs(
    run: Run, runs: list[tuple[str, object]], load: Callable[[str], pd.DataFrame], seconds: float
) -> Table:
    start = monotonic()
    made = Table()
    horizons = TABLE_HORIZONS if run.horizon is None else (run.horizon,)
    bars = made.bars
    for place, (symbol, version) in enumerate(runs[:TABLE_LINES]):
        if monotonic() - start >= seconds:
            left = names_of(runs[place:TABLE_LINES])
            made.left.append(f"Not run, because the {seconds:g} seconds were used up: {left}.")
            break
        if symbol not in bars:
            try:
                bars[symbol] = load(symbol)
            except (SetupLabError, TerminalApiError, LocalDataError) as error:
                bars[symbol] = None
                made.unread[symbol] = error
                made.failed.setdefault(str(error), []).append((symbol, None))
        frame = bars[symbol]
        if frame is None:
            continue
        try:
            result = _setup(run, frame, symbol, version, horizons)
        except RULE_ERRORS as error:
            # One version that fails must not hide the runs that are already in the ledger.
            plain = isinstance(error, SetupLabError | LocalDataError)
            kind = "" if plain else f"{type(error).__name__}: "
            reason = cut(f"{kind}{error}", REASON)
            made.failed.setdefault(reason, []).append((symbol, version))
            continue
        if result.data["horizons"]:
            made.done.append((symbol, version, result.data))
        else:  # too few bars, so the text is the reason
            made.failed.setdefault(result.text, []).append((symbol, version))
    if len(runs) > TABLE_LINES:
        left = names_of(runs[TABLE_LINES:])
        made.left.append(f"Not run, because one table holds {TABLE_LINES} lines: {left}.")
    return made


def _run_table(
    record: Record,
    run: Run,
    markets: list[str],
    load: Callable[[str], pd.DataFrame],
    asked: Asked,
) -> Answer | str:
    named = asked.version is not None
    versions = [asked.version] if named else in_order_of_size(run.versions) or [None]
    runs = [(market, v) for market in markets for v in versions]
    made = _make_runs(run, runs, load, asked.seconds)
    failed = [f"No result for {names_of(runs)}: {reason}" for reason, runs in made.failed.items()]
    # One hint for all markets, because the errors above it are grouped. `since` reads no LSE bars.
    unread = {} if asked.since else made.unread
    hint = offer(unread, asked.my_data, functools.partial(asked.again, record.id))
    trouble = [*failed, *([hint] if hint else []), *made.left]
    if not made.done:
        return "\n".join(trouble)
    first, count = made.done[0][2], len(made.done)
    unwritten = [(symbol, v) for symbol, v, data in made.done if not data["run_id"]]
    if asked.since:
        source_lines = [f"{LONG_BARS}.", dividend_note(first["symbol"], None)]
    else:
        read = dict.fromkeys(market for market, *_ in made.done)
        contracts = contracts_note(m for m in read if not from_file(m, asked.my_data))
        source_lines = [line for line in (line_of(read, asked.my_data), contracts) if line]
    under = [
        *cell_lines(made),
        *source_lines,
        costs_line(first["commission_pct"], first["commission_from"]),
        *bar_fault_lines(made),
        *lookahead_lines(made),
        *repeat_lines(made),
        *([f"Not recorded; not in the try count: {names_of(unwritten)}."] if unwritten else []),
        f"{count} runs were made. The best of several is partly luck."
        if count > 1
        else "1 run was made.",
        "Random dates: same market, same count.",
        "UTC days; stock lists hold survivors only.",
        *trouble,
    ]
    looks = [(names_of([(m, v)]), made.bars[m], data) for m, v, data in made.done]
    under += _under(run, looks)
    under += filter_lines(record.id, run, made.bars, made.done)
    under += few_matches(record, [data for *_, data in made.done])
    return Answer(table_text(made), [data["run_id"] for *_, data in made.done], under)


# --- one run ---------------------------------------------------------------------------------


def _run_setup(record: Record, run: Run, asked: Asked) -> Answer | str:
    markets = asked.markets or run.markets[:1]
    if asked.since:
        markets, load = plain_names(markets), functools.partial(_long_bars, since=asked.since)
    if not markets:
        return no_market(record)
    if asked.many or (run.versions and asked.version is None):
        if not asked.since:
            load = functools.partial(load_bars, my_data=asked.my_data, call="")
        return _run_table(record, run, markets, load, asked)
    if not asked.since:
        again = asked.again(record.id, markets[:1])
        load = functools.partial(load_bars, my_data=asked.my_data, call=again)
    horizons = None if run.horizon is None else [run.horizon]
    market, bars = markets[0], load(markets[0])
    result = _setup(run, bars, market, asked.version, horizons)
    under = _under(run, [(market, bars, result.data)])
    under += few_matches(record, [result.data])
    return Answer(result.text, [result.data["run_id"]], under)


def _run_group(record: Record, run: Run, asked: Asked) -> Answer | str:
    """The setup on every market of a class of the bars library: one call and one ledger row."""
    result = setup_many(
        _rule(run, asked.version),
        group=asked.group,
        warmup=run.warmup,
        horizons=TABLE_HORIZONS if run.horizon is None else (run.horizon,),
        name=record.id,
        seconds=min(asked.seconds, MANY_SECONDS),
    )
    if "run_id" not in result.data:  # no market was read, so nothing was tried
        return result.text
    names = names_of([(market, None) for market in asked.markets])
    unused = f"group= reads all its markets, so {names} had no effect.\n" if names else ""
    load = load_coin if asked.group.strip().lower() == WIDE else stored_bars
    under = outside.in_group(run.code, result.data, load)
    return Answer(unused + result.text, [result.data["run_id"]], under)


def _run_panel(record: Record, run: Run, asked: Asked) -> Answer:
    result = panel_test(
        _function(run, "factor"),
        name=record.id,
        horizon=run.horizon or DEFAULT_HORIZON,
        source=run.code,
    )
    unused = ""
    if asked.markets:
        names = names_of([(market, None) for market in asked.markets])
        were = "was" if len(asked.markets) == 1 else "were"
        unused = f"This idea ranks many markets, so {names} {were} not used.\n"
    if asked.since:
        unused += RANKS_MANY
    return Answer(unused + result["text"], [result["runId"]])


def _run_sweep(record: Record, run: Run, asked: Asked) -> Answer:
    options = {"params": dict(asked.params)} if asked.params else None
    symbols = asked.markets or run.markets or None
    with contextlib.redirect_stdout(io.StringIO()):  # it prints the text it also returns
        result = sweep(
            run.code,
            symbols=symbols,
            options=options,
            seconds=asked.seconds,
            my_data=asked.my_data,
            call=functools.partial(asked.again, record.id),
        )
    run_ids = [row["runId"] for row in result["rows"] if row["ok"]]
    lines = episodes.of_script(run, run_ids)
    if len(lines) > TABLE_LINES:  # too many to keep whole: they are cut, and counted, with the rows
        return Answer("\n".join([result["text"], *lines]), run_ids)
    return Answer(result["text"], run_ids, lines)


def _run_long(record: Record, run: Run, asked: Asked, since: str) -> Answer | str:
    """A script on one long file, with dividends and interest on idle cash."""
    markets = plain_names(asked.markets or run.markets)
    if not markets:
        return no_market(record)
    market, *others = markets
    _long_bars(market, since)  # a day without bars is a sentence, not a recorded run with an error
    result = long_test(run.code, market, params=asked.params, start=since)
    left = names_of([(other, None) for other in others])
    named = f"This ran on {market} alone, not on {left}.\n" if left else ""
    run_ids = [result.data["run"]]
    return Answer(named + result.text, run_ids, episodes.of_script(run, run_ids))


# --- the call --------------------------------------------------------------------------------


def _run_record(record: Record, studied: list[str], asked: Asked) -> str:
    run = record.run
    if run is None:
        said = (
            "This idea has no code yet. Its page says what to build. "
            f"{DATA_NOTE} {record.can_test_today}"
        )
        return "\n".join([*studied, said, *way_on(record.id)])
    answer: Answer | str = not_possible(run, asked)
    if not answer:
        try:
            if asked.group:
                if asked.version is None and run.versions:
                    asked = replace(asked, version=run.versions[0])
                answer = _run_group(record, run, asked)
            elif run.run_with == "sweep" and asked.since:
                answer = _run_long(record, run, asked, asked.since)
            elif run.run_with == "sweep":
                answer = _run_sweep(record, run, asked)
            elif run.run_with == "panel_test":
                answer = _run_panel(record, run, asked)
            else:
                answer = _run_setup(record, run, asked)
        except ERRORS as error:
            answer = str(error)
    if isinstance(answer, str):
        return "\n".join([*studied, answer])
    recorded = [n for n in answer.run_ids if n]  # 0 is a run the ledger could not record
    if recorded:
        try:
            note_runs(record.id, recorded)
        except IdeaNotesError as error:
            answer.under.append(f"This run was not noted as tried. {error}")
    return whole_text(record, run, studied, asked.version, answer)


def as_day(since: object) -> str | None:
    """The day as text, or None for what is no day."""
    try:
        found = pd.Timestamp(str(since))  # as text, or the number 1993 would be a moment in 1970
    except ValueError:
        return None
    return None if pd.isna(found) else f"{found:%Y-%m-%d}"


def run_idea(
    id: str,
    *,
    symbol: str | Sequence[str] | None = None,
    version: int | float | str | None = None,
    params: Mapping | None = None,
    since: str | None = None,
    group: str | None = None,
    my_data: MyData = False,
    seconds: float = 540,
) -> str:
    """Run one idea by its id and return the tool's own text under the idea's rule and source.

    A setup with versions, or on a list of markets, gives one line for each run instead; name one
    `version` and one market for the full text. `params` are the settings of an idea that `sweep`
    runs. `since` ("1993-01-01") uses the long files of this computer: a script with dividends and
    interest on cash, a setup on prices alone. `group` ("stocks", "ETFs", "coins" or "all") asks a
    setup of every market of that kind. `my_data=True` reads the owner's own price files in My Data,
    and a list of names only these. `seconds` limits the ways to run that read many markets.
    """
    start = None if since is None else as_day(since)
    if since is not None and start is None:
        return f'since= takes a day such as "1993-01-01", not {since!r}.'
    pages = load_shelf()
    # The shelf first: its ids are never library ids, but one can equal the name of a record.
    record = next((r for r in pages.ideas if r.id == id), None)
    if record is not None:
        studied = [study_line(s) for s in pages.studies if s.id == record.study]
    else:
        try:
            record = find_record(id)
        except LibraryError as error:
            return "\n".join([str(error), *pages.trouble()])
        rules = [record.run.rule] if record.run else []
        studied = studied_lines(pages.studies, record.name, rules)
    many = not isinstance(symbol, str | None)
    markets = list(dict.fromkeys(m for m in (symbol if many else [symbol]) if m))
    asked = Asked(markets, many and bool(markets), version, params, seconds, start, group, my_data)
    return _run_record(record, studied, asked)
