"""What is on record about one idea, and each of its runs told as one step.

Why it is built this way: a story is only worth something when nothing in it was made up, so a step
is written from what the ledger and the run store hold and from nothing else. A run belongs to the
idea when the owner saved it or added it, when it has the script of such a run, or when it is a
closer look at one of these. What changed is said between two tests; a look changes nothing, so it
is passed over. `ideas/story.py` puts the steps between the other parts of the story.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from alpha_terminal.compare_runs import code_changes, setting_changes
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.lookahead import figures_in
from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.ideas.card import card_names, page_card, runs_of
from alpha_terminal.ideas.records import key_of
from alpha_terminal.ideas.saved import load_ideas, with_name
from alpha_terminal.ideas.source import source_of
from alpha_terminal.reports.words import kind_words, market_parts
from alpha_terminal.setup_lab.controls import TRADES
from alpha_terminal.setup_lab.report import percent, trades_words
from alpha_terminal.text import cut

LOOKS = ("look", "stress")
FIRST_SHOWN, NEWEST_SHOWN = 5, 35
CODE_LINES = 8
NAME_CHARS = 80
SOURCE_CHARS = 300
NO_REASON = "no reason recorded"


@dataclass(frozen=True)
class Code:
    """Lines that stand word for word, with their own spaces."""

    text: str


@dataclass(frozen=True)
class Table:
    rows: tuple[tuple[str, ...], ...]  # the first row names the columns


Item = str | Code | Table


@dataclass(frozen=True)
class Part:
    heading: str
    items: tuple[Item, ...]


class StoryError(ValueError):
    """There is no story to tell; the message is a plain sentence."""


def failed(row: Mapping) -> bool:
    return bool(row.get("error")) or "error" in (row.get("labels") or [])


def is_test(row: Mapping) -> bool:
    return row.get("kind") not in LOOKS


def market_name(row: Mapping) -> str:
    return " ".join(part for part in market_parts(row) if part)


def looked_at(row: Mapping) -> int | None:
    """The run a closer look was made at."""
    return (row.get("options") or {}).get("run") if not is_test(row) else None


def runs_of_idea(rows: Sequence[Mapping], named: Sequence[int]) -> list[Mapping]:
    """The ledger rows of the idea whose saved and added runs are `named`, oldest first."""
    own = [row for row in rows if row["run_index"] in named]
    scripts = {row["script_hash"] for row in own if row.get("script_hash")}
    found = {row["run_index"] for row in own}
    found |= {row["run_index"] for row in rows if row.get("script_hash") in scripts}
    for row in rows:
        options = row.get("options") or {}
        if not is_test(row) and (options.get("run") in found or options.get("with") in found):
            found.add(row["run_index"])
    return [row for row in rows if row["run_index"] in found]


@dataclass(frozen=True)
class Records:
    """Everything the story of one idea is told from."""

    title: str
    idea: Mapping | None  # the saved idea
    has_card: bool
    stated: Sequence[str]  # the lines of its card
    source: Sequence[str]  # where the card says the idea comes from
    reasons: Mapping[int, str]
    rows: Sequence[Mapping]  # the runs of the idea
    ledger: Sequence[Mapping]

    @property
    def newest(self) -> Mapping | None:
        """The newest test that ended without an error; one with figures comes before one without.

        A setup scan or a setup trade leaves no figures in the ledger, so it cannot tell a result.
        """
        done = [row for row in self.rows if is_test(row) and not failed(row)]
        return next(
            (row for row in reversed(done) if figures_in(row.get("readings") or {})),
            done[-1] if done else None,
        )

    def newest_with(self, key: str) -> Mapping | None:
        done = [
            r for r in self.rows if is_test(r) and (r.get("readings") or {}).get(key) is not None
        ]
        return done[-1] if done else None


def _unknown(name: str, names: Sequence[str], count: int) -> str:
    name = cut(name, NAME_CHARS)
    if name.isdecimal():
        return f"There is no idea and no run {name}. The newest run is {count}."
    if not names:
        return (
            f'There is no idea "{name}" yet. Save one with save_idea, write a card, or give the '
            "number of a run."
        )
    by_key = {key_of(one): one for one in names}
    close = difflib.get_close_matches(key_of(name), by_key, n=3, cutoff=0)
    listed = ", ".join(f'"{cut(by_key[key], NAME_CHARS)}"' for key in close)
    return f'There is no idea "{name}". Close names: {listed}.'


def records_of(name: str) -> Records:
    """The records of the idea `name`; raises `StoryError` when no idea and no run has it."""
    ledger, key = read_rows(), key_of(name)
    ideas = load_ideas()
    title = " ".join(str(name).split())
    idea = with_name(ideas, title)
    carded = next((one for one in card_names() if key_of(one) == key), None)
    added = dict(runs_of(name))
    title = idea["name"] if idea else carded or title
    named = [*([idea["run"]] if idea and idea["run"] is not None else []), *added]
    if idea is None and carded is None and not added:
        if not (key.isdecimal() and 1 <= int(key) <= len(ledger)):
            known = list(dict.fromkeys([*(one["name"] for one in ideas), *card_names()]))
            raise StoryError(_unknown(str(name), known, len(ledger)))
        title, named = f"run {int(key)}", [int(key)]
    stated, source = page_card(name)[0], source_of(name)
    origin = source.short_lines(SOURCE_CHARS) if source else []
    return Records(
        title, idea, carded is not None, stated, origin, added, runs_of_idea(ledger, named), ledger
    )


# --- the steps


def script_of(row: Mapping) -> str | None:
    try:
        return load_script(row.get("script_sha256") or "")
    except RunStoreError:
        return None


def paid(row: Mapping) -> str:
    pct = (row.get("costs") or {}).get("pct")
    if pct is None:
        return "commission not on record"
    return f"commission {pct:.2f}% a side" if pct > 0 else "not after costs"


def result_line(row: Mapping) -> str:
    """What the run measured, in one line; the figures are the row's own."""
    if failed(row):
        reason = " ".join(str(row.get("error") or "no reason on record").split())[:200]
        return f"It ended with an error: {reason.rstrip('.')}."
    readings = row.get("readings") or {}
    said = []
    if readings.get("sharpeRatio") is not None:
        said.append(f"Sharpe {readings['sharpeRatio']:.2f}")
    elif readings.get("alphaOosSharpe") is not None:
        said.append(f"out-of-sample Sharpe {readings['alphaOosSharpe']:.2f}")
    if readings.get("totalTrades") is not None:
        count = readings["totalTrades"]
        said.append(f"{count:,} trade{'' if count == 1 else 's'}")
    if readings.get("horizons"):
        held, figures = middle_horizon(readings["horizons"])
        matches = readings.get("matches", 0)
        if readings.get("counted") == TRADES:
            said.append(trades_words(figures["n"]))
        else:
            said.append(f"{matches:,} match{'' if matches == 1 else 'es'}")
        said += [f"{percent(figures['mean'])} on average over {held} bars"] * (figures["n"] > 0)
    line = ", ".join([*said, paid(row)] if said else ["no figures on record", paid(row)])
    return f"{line[0].upper()}{line[1:]}."


def middle_horizon(horizons: Mapping[str, Mapping]) -> tuple[str, Mapping]:
    """The horizon in the middle of those tested, so that no result decides which one is told."""
    keys = sorted(horizons, key=int)
    middle = keys[len(keys) // 2]
    return middle, horizons[middle]


def _what(row: Mapping) -> str:
    kind = kind_words(row.get("kind"))
    if is_test(row):
        return kind
    other = (row.get("options") or {}).get("with")
    name = f" ({row['look']})" if row.get("look") else ""
    return f"{kind}{name} at run {looked_at(row)}" + (f", with run {other}" if other else "")


def _changes(before: Mapping, row: Mapping) -> list[Item]:
    """What differs from the test before: the code first, then the settings."""
    first = before["run_index"]
    old, new = script_of(before), script_of(row)
    lines = [] if old is None or new is None else code_changes(old, new)
    settings = setting_changes(before, row)
    said: list[Item] = []
    if lines:
        out = sum(line.startswith("-") for line in lines)
        said.append(
            f"Changed since run {first}: {out} code line{'' if out == 1 else 's'} taken out, "
            f"{len(lines) - out} put in."
        )
        said.append(Code("\n".join(f"{line[0]} {line[1:]}" for line in lines[:CODE_LINES])))
        if len(lines) > CODE_LINES:
            said.append(f"{len(lines) - CODE_LINES} more changed lines are not shown here.")
    elif old is None or new is None:
        said.append(f"The rule was not compared with that of run {first}: one is not on record.")
    if settings:
        said.append(" ".join(settings))
    # `setting_changes` tells what a row does not hold, so here both rows hold all of these.
    if not said:
        said.append(
            f"Since run {first} the code, the market, the dates, the commission and the settings "
            "of the script are the same."
        )
    return said


def steps(rows: Sequence[Mapping], reasons: Mapping[int, str]) -> list[Item]:
    """One step a run. More than forty: the first five and the newest, and how many are left out."""
    if not rows:
        return ["No run of this idea is on record."]
    hidden = max(0, len(rows) - FIRST_SHOWN - NEWEST_SHOWN)
    said: list[Item] = []
    before: Mapping | None = None
    for number, row in enumerate(rows, start=1):
        shown = not FIRST_SHOWN < number <= FIRST_SHOWN + hidden
        if shown:
            run, made = row["run_index"], str(row.get("recorded_at"))[:10]
            head = f"Step {number}: run {run}, {made}, {_what(row)}, {market_name(row)}."
            measured = [result_line(row)] if is_test(row) or failed(row) else []
            said.append(" ".join([head, *measured]))
            reason = reasons.get(run)
            said.append(f"Reason: {reason.rstrip('.')}." if reason else f"Reason: {NO_REASON}.")
            if is_test(row) and before is not None:
                said += _changes(before, row)
        elif number == FIRST_SHOWN + 1:
            said.append(
                f"Steps {number} to {FIRST_SHOWN + hidden}: {hidden} not shown. They are in the "
                "Research runs table."
            )
        if is_test(row):
            before = row
    return said
