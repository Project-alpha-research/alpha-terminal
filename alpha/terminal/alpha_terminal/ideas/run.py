"""Run one idea by its id: in full, or in several versions and on several markets side by side.

Why it is built this way: a record with a `[run]` table holds code for a tool that already exists
(Setup Lab, the panel reading or the sweep), so this module only hands the code over. The tool
writes the ledger row; here we note which run belongs to which idea (`tried.py`), because the ledger
does not know the library. Several versions or markets of a setup are several calls of the same
Setup Lab, and one table takes a line from each, so a line can never differ from the full text of
that run. A past study of the owner on the same topic is said first and refuses nothing. The
assistant reads up to 3,000 characters of a printed answer, so what a longer one loses is said, and
a look-ahead sentence or a run number is never lost.
"""

from __future__ import annotations

import contextlib
import functools
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from time import monotonic

import numpy as np
import pandas as pd

from alpha_terminal.ideas.library import DATA_NOTE, LibraryError, Record, Run, find_record
from alpha_terminal.ideas.shelf import load_shelf, studied_lines, study_line
from alpha_terminal.ideas.tried import IdeaNotesError, note_runs
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.research.panel_test import PanelTestError, panel_test
from alpha_terminal.setup_lab import SetupLabError, load_bars, setup_lab
from alpha_terminal.setup_lab.report import costs_line, percent
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import MAX_TEXT, cut, fit, table

DEFAULT_HORIZON = 5
TABLE_HORIZONS = (5, 20)
TABLE_LINES = 12
NAMED = 20  # runs named in one sentence before the rest is only counted
REASON = 200  # characters of an error that a rule raised
TOP_LINE = 300  # characters of a line of the head when nothing else is left to shorten
PAGE_REST = "The page of this idea holds the rest."
# A line of a tool's text that is never cut.
_KEPT = re.compile(r"look-ahead|not recorded|\brun \d", re.IGNORECASE)


@dataclass(frozen=True)
class Answer:
    """What the tools gave: the text, the runs, and the lines under it that always stay."""

    text: str
    run_ids: list[int]
    under: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Asked:
    """What the caller of `run_idea` named; `many` is true for a list of markets."""

    markets: list[str]
    many: bool
    version: int | float | str | None
    params: Mapping | None
    seconds: float


def _function(run: Run, name: str):
    space: dict = {"pd": pd, "np": np}
    exec(run.code, space)
    return space[name]


def _setup(run: Run, bars: pd.DataFrame, symbol: str, version, horizons: Sequence[int] | None):
    rule = _function(run, "rule")
    if version is not None:
        rule = functools.partial(rule, version=version)
    more = {} if horizons is None else {"horizons": horizons}
    return setup_lab(bars, rule, symbol=symbol, warmup=run.warmup, **more)


# --- the short table -------------------------------------------------------------------------


@dataclass
class _Table:
    """The runs of one table: those made, those that failed and those left out."""

    done: list[tuple[str, object, dict]] = field(default_factory=list)  # market, version, data
    failed: dict[str, list] = field(default_factory=dict)  # the runs or markets of each reason
    left: list[str] = field(default_factory=list)


def _name(symbol: str, version: object) -> str:
    return symbol if version is None else f"{symbol} {version}"


def _names(runs: Sequence[tuple[str, object]]) -> str:
    more = f" and {len(runs) - NAMED} more" if len(runs) > NAMED else ""
    return ", ".join(_name(*run) for run in runs[:NAMED]) + more


def _make_runs(run: Run, runs: list[tuple[str, object]], seconds: float) -> _Table:
    start = monotonic()
    made = _Table()
    horizons = TABLE_HORIZONS if run.horizon is None else (run.horizon,)
    bars: dict[str, pd.DataFrame | None] = {}
    for place, (symbol, version) in enumerate(runs[:TABLE_LINES]):
        if monotonic() - start >= seconds:
            left = _names(runs[place:TABLE_LINES])
            made.left.append(f"Not run, because the {seconds:g} seconds were used up: {left}.")
            break
        if symbol not in bars:
            try:
                bars[symbol] = load_bars(symbol)
            except (SetupLabError, TerminalApiError) as error:
                bars[symbol] = None
                made.failed.setdefault(str(error), []).append((symbol, None))
        frame = bars[symbol]
        if frame is None:
            continue
        try:
            result = _setup(run, frame, symbol, version, horizons)
        except RULE_ERRORS as error:
            # One version that fails must not hide the runs that are already in the ledger.
            kind = "" if isinstance(error, SetupLabError) else f"{type(error).__name__}: "
            reason = cut(f"{kind}{error}", REASON)
            made.failed.setdefault(reason, []).append((symbol, version))
            continue
        if result.data["horizons"]:
            made.done.append((symbol, version, result.data))
        else:  # too few bars, so the text is the reason
            made.failed.setdefault(result.text, []).append((symbol, version))
    if len(runs) > TABLE_LINES:
        left = _names(runs[TABLE_LINES:])
        made.left.append(f"Not run, because one table holds {TABLE_LINES} lines: {left}.")
    return made


def _bare(value: float | None) -> str:
    return percent(value).rstrip("%")


def _cells(row: dict) -> list[str]:
    """The figures of one horizon; the head of the table says that they are percents."""
    if not row["n"]:
        return ["no match", "", "", "", ""]
    # The reason stands once under the table: here it would widen every line and push runs out.
    limits = "no range"
    if row["range"] is not None:
        limits = " to ".join(_bare(end) for end in row["range"])
    return [
        _bare(row["mean"]),
        _bare(row["random_mean"]),
        f"{_bare(row['diff'])} ({limits})",
        _bare(row["earlier"]["mean"]),
        _bare(row["recent"]["mean"]),
    ]


def _table_text(made: _Table) -> str:
    first = made.done[0][2]
    head = ["market", "version", "matches"]
    for horizon in first["horizons"]:
        head += [f"h={horizon} mean", "random", "difference (95% range)", "earlier", "recent"]
    rows = [
        [
            symbol,
            "-" if version is None else str(version),
            str(len(data["match_bars"])),
            *(cell for row in data["horizons"].values() for cell in _cells(row)),
        ]
        for symbol, version, data in made.done
    ]
    after = "after costs" if first["commission_pct"] > 0 else "not after costs"
    title = f"Setup Lab, daily bars. Mean % {after}, h bars after each separate match."
    return f"{title}\n{table([head, *rows])}"


def _lookahead_lines(made: _Table) -> list[str]:
    """The two sentences of the look-ahead check, each with every run it is true for."""
    flagged, unchecked = [], []
    for symbol, version, data in made.done:
        check = data["lookahead"]
        for count, runs in ((len(check["flags"]), flagged), (check["errors"], unchecked)):
            if count:
                runs.append(f"{_name(symbol, version)} ({count} of {check['checked']})")
    lines = []
    if flagged:
        lines.append(
            f"Look-ahead suspected in {', '.join(flagged)}: the rule gave a different answer at "
            "that many of the bars checked when later bars were removed."
        )
    if unchecked:
        lines.append(
            f"Look-ahead not checked everywhere in {', '.join(unchecked)}: the rule raised an "
            "error on that many cut copies of the bars."
        )
    return lines


def _run_table(run: Run, markets: list[str], version: object, seconds: float) -> Answer | str:
    versions = [version] if version is not None else run.versions or [None]
    made = _make_runs(run, [(market, v) for market in markets for v in versions], seconds)
    failed = [f"No result for {_names(runs)}: {reason}" for reason, runs in made.failed.items()]
    trouble = [*failed, *made.left]
    if not made.done:
        return "\n".join(trouble)
    first, count = made.done[0][2], len(made.done)
    unwritten = [(symbol, v) for symbol, v, data in made.done if not data["run_id"]]
    alone = any(row["n"] == 1 for *_, data in made.done for row in data["horizons"].values())
    under = [
        *(["No range: one match."] if alone else []),
        costs_line(first["commission_pct"], first["commission_from"]),
        *_lookahead_lines(made),
        *([f"Not recorded; not in the try count: {_names(unwritten)}."] if unwritten else []),
        f"{count} runs were made. The best of several is partly luck."
        if count > 1
        else "1 run was made.",
        "Random dates: same market, same count.",
        "UTC days; stock lists hold survivors only.",
        *trouble,
    ]
    return Answer(_table_text(made), [data["run_id"] for *_, data in made.done], under)


# --- one run ---------------------------------------------------------------------------------


def _run_setup(record: Record, run: Run, asked: Asked) -> Answer | str:
    markets = asked.markets or run.markets[:1]
    if not markets:
        return f'This idea names no market. Name one: run_idea("{record.id}", symbol="SPY").'
    if asked.many or (run.versions and asked.version is None):
        return _run_table(run, markets, asked.version, asked.seconds)
    horizons = None if run.horizon is None else [run.horizon]
    result = _setup(run, load_bars(markets[0]), markets[0], asked.version, horizons)
    return Answer(result.text, [result.data["run_id"]])


def _run_panel(record: Record, run: Run, asked: Asked) -> Answer:
    result = panel_test(
        _function(run, "factor"),
        name=record.id,
        horizon=run.horizon or DEFAULT_HORIZON,
        source=run.code,
    )
    unused = ""
    if asked.markets:
        names = _names([(market, None) for market in asked.markets])
        were = "was" if len(asked.markets) == 1 else "were"
        unused = f"This idea ranks many markets, so {names} {were} not used.\n"
    return Answer(unused + result["text"], [result["runId"]])


def _run_sweep(run: Run, asked: Asked) -> Answer:
    options = {"params": dict(asked.params)} if asked.params else None
    symbols = asked.markets or run.markets or None
    with contextlib.redirect_stdout(io.StringIO()):  # it prints the text it also returns
        result = sweep(run.code, symbols=symbols, options=options, seconds=asked.seconds)
    return Answer(result["text"], [row["runId"] for row in result["rows"] if row["ok"]])


def _not_possible(run: Run, asked: Asked) -> str:
    """A sentence when the idea has no such version or takes no settings, else nothing."""
    if asked.params and run.run_with != "sweep":
        return "This idea takes no settings. Only an idea that sweep runs takes params."
    if asked.version is None or asked.version in run.versions:
        return ""
    if not run.versions:
        return "This idea has no versions, so ask for it without one."
    listed = ", ".join(map(str, run.versions))
    return f"This idea has no version {asked.version}. Its versions are: {listed}."


# --- the text --------------------------------------------------------------------------------


def _shortened(top: list[str], answer: Answer) -> str:
    """The text with whole lines cut from the end of the tool's own text until it fits."""
    # A line that starts with spaces belongs to the one above it: the earlier and recent means
    # never go, or stay, without the figures they split.
    parts = re.split(r"\n(?! )", answer.text)
    loose = [i for i, part in enumerate(parts) if not _KEPT.search(part)]

    def left_out(count: int) -> str:
        lines = sum(parts[i].count("\n") + 1 for i in loose[len(loose) - count :])
        words = "line of the result was" if lines == 1 else "lines of the result were"
        return f"{lines} {words} cut." if lines else ""

    def draw(shown: Sequence[int]) -> list[str]:
        gone = set(loose[len(shown) :])
        return [part for i, part in enumerate(parts) if i not in gone]

    return fit([*top, PAGE_REST, ""], loose, answer.under, left_out=left_out, draw=draw)


def _whole_text(record: Record, run: Run, studied: list[str], version, answer: Answer) -> str:
    source = record.source
    year = source.year if source.year is not None else "year not stated"
    top = [
        *studied,
        record.name,
        f"Rule: {run.rule}",
        *([] if version is None else [f"Version: {version}"]),
        f"What differs from the source: {run.differs}",
    ]
    origin = f"Source: {source.authors} ({year}), {source.title}, {source.venue}, {source.url}"
    data_note = f"Data held: {run.data_held}. {run.data_note}"
    later = f"What later work found: {record.decay_evidence}"
    text = fit(
        top,
        [data_note, origin, later],  # the last one goes first
        ["", answer.text, *answer.under],
        left_out=lambda count: PAGE_REST if count else "",
        draw=lambda shown: [line for line in (origin, data_note, later) if line in shown],
    )
    if len(text) >= MAX_TEXT:
        text = _shortened(top, answer)
    if len(text) >= MAX_TEXT:
        text = _shortened([cut(line, TOP_LINE) for line in top], answer)
    return text


def _run_record(record: Record, studied: list[str], asked: Asked) -> str:
    run = record.run
    if run is None:
        said = (
            "This idea has no code yet. Its page says what to build. "
            f"{DATA_NOTE} {record.can_test_today}"
        )
        return "\n".join([*studied, said])
    answer: Answer | str = _not_possible(run, asked)
    if not answer:
        try:
            if run.run_with == "sweep":
                answer = _run_sweep(run, asked)
            elif run.run_with == "panel_test":
                answer = _run_panel(record, run, asked)
            else:
                answer = _run_setup(record, run, asked)
        except (SetupLabError, PanelTestError, BarsStoreError, TerminalApiError) as error:
            answer = str(error)
    if isinstance(answer, str):
        return "\n".join([*studied, answer])
    recorded = [n for n in answer.run_ids if n]  # 0 is a run the ledger could not record
    if recorded:
        try:
            note_runs(record.id, recorded)
        except IdeaNotesError as error:
            answer.under.append(f"This run was not noted as tried. {error}")
    return _whole_text(record, run, studied, asked.version, answer)


def run_idea(
    id: str,
    *,
    symbol: str | Sequence[str] | None = None,
    version: int | float | str | None = None,
    params: Mapping | None = None,
    seconds: float = 540,
) -> str:
    """Run one idea by its id and return the tool's own text under the idea's rule and source.

    A setup with versions, or on a list of markets, gives one line for each run instead; name one
    `version` and one market for the full text. `params` are the settings of an idea that `sweep`
    runs. `seconds` limits a sweep and a table, the ways to run that ask for many markets.
    """
    pages = load_shelf()
    try:
        record = find_record(id)
    except LibraryError as error:
        found = next((r for r in pages.ideas if r.id == id), None)
        if found is None:
            return "\n".join([str(error), *pages.trouble()])
        record = found
        studied = [study_line(s) for s in pages.studies if s.id == record.study]
    else:
        rules = [record.run.rule] if record.run else []
        studied = studied_lines(pages.studies, record.name, rules)
    many = not isinstance(symbol, str | None)
    markets = list(dict.fromkeys(m for m in (symbol if many else [symbol]) if m))
    return _run_record(
        record, studied, Asked(markets, many and bool(markets), version, params, seconds)
    )
