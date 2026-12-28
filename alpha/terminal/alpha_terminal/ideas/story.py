"""The story of one idea on one page: from the claim to the newest result, from the records alone.

Why it is built this way: the owner wants to explain how a result came to be, and memory leaves out
the tests that did not work. So the story is put together from the idea's card, the run ledger, the
stored scripts and the paper journal, and a part without a record is left out or says so. All of it
is one list of parts, and every output is drawn from that list, so that two outputs cannot differ.
The story measures nothing: it writes no ledger row and adds no try. The page is private.

Prompt: "Explain how we got to this result."
"""

from __future__ import annotations

import ast
import io
import math
import re
import textwrap
import tokenize
from collections.abc import Mapping, Sequence

from lse_terminal.backtest.contract import _PIN_RE

from alpha_terminal.engine.ledger import LedgerError
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.trials import earlier_looks, is_at_market
from alpha_terminal.follow.book import journal, paper_returns
from alpha_terminal.follow.show import FEW_DAYS
from alpha_terminal.ideas.card import LABELS
from alpha_terminal.ideas.records import RecordsError, key_of
from alpha_terminal.ideas.saved import PAGE_ERRORS, SavedIdeaError
from alpha_terminal.ideas.story_records import (
    NAME_CHARS,
    Code,
    Item,
    Part,
    Records,
    StoryError,
    Table,
    failed,
    is_test,
    looked_at,
    market_name,
    paid,
    records_of,
    result_line,
    script_of,
    steps,
)
from alpha_terminal.journal import JournalError
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.setup_page import results_lines
from alpha_terminal.reports.words import (
    READING_LABELS,
    SPLIT_NOTE,
    headline_lines,
    plain_reading,
    split_table,
)
from alpha_terminal.reports.write import write_changed_page
from alpha_terminal.setup_lab.report import percent
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import cut, day, table

__all__ = ["Code", "Part", "Table", "idea_story", "story_parts"]

WRAP = 100  # characters in a line of the page
QUOTED_LINES = 10  # of the script's own words
DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
NO_CARD = "No card was written."
NO_WORDS = (
    "The script has no docstring and no comment line to quote; it stands at the end of this story."
)
NOT_LOOKED_AT = "not looked at"
# What can keep a story from being told; each says in a sentence what to do.
PROBLEMS = (StoryError, LedgerError, RecordsError, SavedIdeaError)
FLAGS = ("alphaDataJumps", "alphaDataGaps")


# --- the parts -----------------------------------------------------------------------------------


def _claim(records: Records) -> list[Item]:
    rivals = f"{LABELS['rivals']}: "
    said = [line for line in records.stated if not line.startswith(rivals)]
    return [*([] if records.has_card else [NO_CARD]), *said, *records.source]


def _rule_text(records: Records) -> tuple[str, str | None]:
    """The heading of the last part and the text of the rule, None when no record holds it."""
    newest = records.newest
    script = script_of(newest) if newest else None
    if script is not None:
        return f"The script of run {newest['run_index']}", script
    if records.idea:
        return f"The rule as it was saved with run {records.idea['run']}", records.idea.get("code")
    return "The rule", None


def own_words(script: str) -> list[str]:
    """What the script says about itself: its docstrings, then its comment lines, word for word.

    A Setup Lab rule is saved as a function, so its words stand in the function's docstring.
    """
    try:
        nodes = [node for node in ast.walk(ast.parse(script)) if isinstance(node, DOCUMENTED)]
        tokens = list(tokenize.generate_tokens(io.StringIO(script).readline))
    except (SyntaxError, ValueError, tokenize.TokenError):
        return []
    nodes.sort(key=lambda node: getattr(node, "lineno", 0))  # the module has no line and is first
    said = [line for node in nodes for line in (ast.get_docstring(node) or "").splitlines()]
    said += [
        token.string
        for token in tokens
        if token.type == tokenize.COMMENT
        and token.line.lstrip().startswith("#")
        and not _PIN_RE.match(token.line)
    ]
    return [line for line in said if line.strip()][:QUOTED_LINES]


def _rule(records: Records) -> list[Item]:
    said: list[Item] = []
    if records.idea and records.idea.get("why"):
        said.append(f"Why it was saved: {records.idea['why']}")
    text = _rule_text(records)[1]
    if text is None:
        return [*said, "The rule is not on record."]
    if words := own_words(text):
        return [*said, "The script's own words:", Code("\n".join(words))]
    return [*said, NO_WORDS]


def _data(records: Records) -> list[Item]:
    """One market a paragraph, from its newest test."""
    newest = {
        market_name(row): row
        for row in records.rows
        if is_test(row) and not failed(row) and row.get("bars_to")
    }
    said = []
    for market, row in newest.items():
        readings = row.get("readings") or {}
        lines = [
            f"{market}: {row.get('bar_count') or 0:,} bars from {day(row.get('bars_from'))} to "
            f"{day(row.get('bars_to'))}, as run {row['run_index']} used them."
        ]
        dropped = {k: v for k, v in readings.items() if k.startswith("alphaBarsDropped")}
        named = {k: v for k, v in dropped.items() if v}
        if dropped and not named:
            lines.append("The cleaning dropped nothing.")
        named |= {key: readings[key] for key in FLAGS if readings.get(key)}
        lines += [f"{READING_LABELS.get(key, key)}: {value}." for key, value in named.items()]
        if source := readings.get("alphaDataSource"):
            lines.append(f"Source: {str(source).rstrip('.')}.")
        said.append(" ".join(lines))
    return said


def _days_seen(records: Records) -> list[Item]:
    markets = list(dict.fromkeys(str(row["market"]) for row in records.rows if row.get("market")))
    said = []
    for market in markets:
        seen = [
            row
            for row in records.ledger
            if is_at_market(row, market) and None not in (row.get("bars_from"), row.get("bars_to"))
        ]
        if not seen:
            continue
        tries = earlier_looks(list(records.ledger), market, "")[0]
        name = "this market" if len(markets) == 1 else " ".join(filter(None, market.split("|")))
        said.append(
            f"Tests on {name} have used the days from {day(min(r['bars_from'] for r in seen))} to "
            f"{day(max(r['bars_to'] for r in seen))} ({tries} {'try' if tries == 1 else 'tries'}). "
            "Only days after that are new to this idea."
        )
    return said


def _beside_random(records: Records) -> str:
    row = records.newest_with("alphaRandomReturnPerYearPct")
    if row is not None:
        found = row["readings"]
        return (
            f"Random dates (run {row['run_index']}): the same trades on random dates made "
            f"{found['alphaRandomReturnPerYearPct']:.1f}% a year in the middle draw, from "
            f"{found['alphaRandomLowPct']:.1f}% to {found['alphaRandomHighPct']:.1f}%; the run was "
            f"above {found['alphaRandomBeatPct']:.0f}% of them."
        )
    row = records.newest_with("horizons")
    if row is None:
        return f"Random dates: {NOT_LOOKED_AT}."
    horizons = sorted(row["readings"]["horizons"].items(), key=lambda pair: int(pair[0]))
    figures = "; ".join(
        f"{held} bars {percent(one['mean'])} beside {percent(one['random_mean'])}"
        for held, one in horizons
    )
    return f"Random dates (run {row['run_index']}), matches beside random dates: {figures}."


def _looked(records: Records, what: str, looks: Sequence[Mapping]) -> str | None:
    if not looks:
        return None
    row = looks[-1]
    return (
        f"{what}: looked at in run {row['run_index']}, for run {looked_at(row)}. "
        "The ledger keeps that it was done; ask for the look again to see its figures."
    )


def _others(records: Records) -> list[Item]:
    rivals = [line for line in records.stated if line.startswith(f"{LABELS['rivals']}: ")]
    row, newest = records.newest_with("alphaHoldReturnPerYearPct"), records.newest
    held = f"Holding the market: {NOT_LOOKED_AT}."
    if row is not None:
        readings = row["readings"]
        own = readings.get("alphaReturnPerYearPct")
        beside = "" if own is None else f", and the run {own:.1f}%"
        held = (
            f"Holding the market (run {row['run_index']}) made "
            f"{readings['alphaHoldReturnPerYearPct']:.1f}% a year{beside}."
        )
    stressed = [r for r in records.rows if r.get("kind") == "stress"]
    costed = [r for r in records.rows if r.get("look") == "real_costs"]
    costs = _looked(records, "Costs", costed)
    if costs is None:
        costs = f"Costs: {NOT_LOOKED_AT}."
        if newest is not None:
            verb = "is" if paid(newest).startswith("not") else "paid"
            costs = f"Costs: run {newest['run_index']} {verb} {paid(newest)}. Other costs: "
            costs += f"{NOT_LOOKED_AT}."
    opposite = _looked(records, "The opposite direction", stressed)
    return [
        *rivals,
        held,
        _beside_random(records),
        opposite or f"The opposite direction: {NOT_LOOKED_AT}.",
        costs,
    ]


def _table(text: str) -> Item:
    """A table of the report pages as cells; its columns stand two or more spaces apart."""
    if "\n" not in text:
        return text
    return Table(tuple(tuple(re.split(r"\s{2,}", line)) for line in text.split("\n")))


def _paper(records: Records) -> list[Item]:
    if records.idea is None:
        return []
    try:
        rows, problems = journal().read()
    except JournalError as error:
        return [str(error)]
    mine = [r for r in rows if r["type"] == "start" and r["idea"] == records.idea["id"]]
    if not mine:
        return []
    plan = mine[-1]
    returns = paper_returns(rows, plan["follow"])
    count = len(returns)
    stopped = any(r["type"] == "end" and r["follow"] == plan["follow"] for r in rows)
    ended = " The follow has ended." if stopped else ""
    if not count:
        return [f"Followed on paper since {plan['start']}: no paper day yet.{ended}", *problems]
    made = math.prod(1 + one for one in returns) - 1
    after = "after costs" if plan["options"]["commission_pct"] > 0 else "not after costs"
    few = " Too few days to tell." if count < FEW_DAYS else ""
    return [
        f"Followed on paper since {plan['start']}: {count} day{'' if count == 1 else 's'}, "
        f"paper return {made:+.2%} {after}.{few}{ended}",
        *problems,
    ]


def _known(records: Records) -> list[Item]:
    newest = records.newest
    if newest is None:
        return ["No run of this idea finished, so nothing is known about its result."]
    readings = newest.get("readings") or {}
    lead = headline_lines(newest, "Newest finished run with figures" if readings else "Newest run")
    if not readings:
        return [*lead, "The ledger keeps no figures of a test of this kind.", *_paper(records)]
    if readings.get("horizons"):
        return [*lead, *(_table(line.text) for line in results_lines(newest)), *_paper(records)]
    split = split_table(newest)
    said: list[Item] = [*lead, *plain_reading(newest)]
    if split is not None:
        said += [SPLIT_NOTE, _table(split)] if "\n" in split else [split]
    return [*said, *_paper(records)]


def _limits(records: Records) -> list[Item]:
    said: list[Item] = [SURVIVORS]
    newest = records.newest
    if newest is not None:
        cost = paid(newest)
        said.append(f"Run {newest['run_index']}: {cost}.")
        said += [
            line
            for line in headline_lines(newest)
            if line.startswith("Look-ahead") or "fills lie outside" in line
        ]
        readings = newest.get("readings") or {}
        notes = readings.get("alphaNotes") or readings.get("notes") or ""
        notes = notes if isinstance(notes, str) else "; ".join(map(str, notes))
        if notes:
            said.append(f"Notes of run {newest['run_index']}: {notes}")
    said.append("This story is made from the records and measures nothing new.")
    if records.rows:
        latest = max(str(row.get("recorded_at"))[:10] for row in records.rows)
        said.append(f"The newest record is of {latest}.")
    return said


def _parts(records: Records) -> list[Part]:
    heading, script = _rule_text(records)
    made = [
        ("The idea", _claim(records)),
        ("The rule", _rule(records)),
        ("The data", _data(records)),
        ("What was done", steps(records.rows, records.reasons)),
        ("Days already seen", _days_seen(records)),
        ("Other explanations", _others(records)),
        ("What is known", _known(records)),
        ("Limits", _limits(records)),
        (heading, [Code(script)] if script else []),
    ]
    return [Part(title, tuple(items)) for title, items in made if items]


def story_parts(name: str) -> list[Part]:
    """The story of the idea `name` as plain data; raises `StoryError` for an unknown name."""
    return _parts(records_of(name))


# --- the page ------------------------------------------------------------------------------------


def _lines(item: Item) -> Line:
    if isinstance(item, Table):
        return Line(table(item.rows), mono=True)
    if isinstance(item, Code):
        return Line(item.text.strip("\n"), 13, mono=True)
    return Line(textwrap.fill(item, WRAP))


def story_blocks(title: str, parts: Sequence[Part]) -> list[dict]:
    """The Notebook page of the story."""
    lines = [Line(title, 28, bold=True)]
    for part in parts:
        lines += [Line(part.heading, 18, bold=True), *map(_lines, part.items)]
    return layout(lines)[0]


def _write(key: str, title: str, parts: Sequence[Part], api: TerminalApi | None) -> str:
    client = api or TerminalApi()
    try:
        receipt = write_changed_page(client, f"story-{key}", title, story_blocks(title, parts))
    except PAGE_ERRORS as error:
        return f"The page was not written. {str(error)[:300]}"
    finally:
        if api is None:
            client.close()
    return f"Open Workspace, Notebook, {receipt.name}."


def _answer(records: Records, place: str) -> str:
    count = len(records.rows)
    silent = sum(not records.reasons.get(row["run_index"]) for row in records.rows)
    newest = records.newest
    result = "No run of it has finished."
    if newest is not None:
        result = f"Newest result: run {newest['run_index']}, {market_name(newest)}. "
        result += result_line(newest)
    return "\n".join(
        [
            f"The story of {cut(records.title, NAME_CHARS)}: "
            f"{count} step{'' if count == 1 else 's'}, "
            f"{silent} of them without a reason on record.",
            result,
            SURVIVORS,
            place,
        ]
    )


def idea_story(name: str, *, api: TerminalApi | None = None) -> str:
    """The call for `run_python`: write the story of an idea, or of a run given by its number."""
    try:
        records = records_of(name)
        parts = _parts(records)
    except PROBLEMS as problem:
        return str(problem)
    title = f"Story: {cut(records.title, NAME_CHARS)}"
    return _answer(records, _write(key_of(str(name)), title, parts, api))
