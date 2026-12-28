"""The page of the hunt: every idea with its reason, also those that led to nothing, and the map.

Why one file: it is written by the last step and only read afterwards, so it opens at once while a
hunt works, and nothing on it comes from outside. pandas draws the tables and escapes every text,
because an idea's name and reason can come from a model or a paper. No colour and no grade stands
beside a finding, and no line is drawn: the owner sees all ideas in one order.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path

import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.hunt import outside, summary
from alpha_terminal.hunt.grounds import SURVIVORS
from alpha_terminal.hunt.makers import GROUNDS, MORE, NOT_YET, TOSS, Ground
from alpha_terminal.hunt.published import FAMILY as PUBLISHED_FAMILY
from alpha_terminal.hunt.reading import MIN_MARKETS
from alpha_terminal.hunt.signals import COIN_FAMILY, FAMILIES, NEEDS
from alpha_terminal.hunt.store import WAITING, Store, hunt_folder
from alpha_terminal.research.bars_store import BarsStoreError

PAGE = "page.html"
CHECK = Path(__file__).resolve().parents[3] / "docs" / "hunt-check.md"
_SCRIPT = Path(__file__).with_name("page.js")
COLUMNS = [
    "Number",
    "Name",
    "Reason",
    "Search, a year after costs",
    "Second look, a year after costs",
    "Corrected number",
    "What to say next",
]
NOBODY = "nobody has looked"
MEANING = (
    "Corrected number 8% means: of ideas with this number or a lower one, about 8 in 100 are luck. "
    "In our trials it was nearer 13, and up to 26 when good ideas are rare. No line is drawn; "
    "every idea is in the table."
)
HOW_READ = (
    "The search and the second look say what an idea earned beside its own group of markets. The "
    "corrected number reads only the part of the second look that four known effects do not "
    "explain, so a high sum can stand beside a high number."
)
FLATTERS = (
    "Little money traded: this effect has been gone since about 2005, so a high number shows how "
    "much today's list flatters."
)
LIMITS = (
    "Small edges: most of them are too small to be seen in the years we have.",
    f"Known years: {summary.KNOWN_YEARS[0].lower()}{summary.KNOWN_YEARS[1:]}",
    "Ended edges: an effect that paid until last year looks the same here as one that still pays.",
    "Paper days: they are the clean test, and they need years to say much.",
)
_STYLE = """
body { font: 14px/1.5 system-ui, sans-serif; margin: 24px auto; max-width: 1200px; padding: 0 16px;
  color: #1a1a1a; background: #fff; }
h1 { font-size: 22px; } h2 { font-size: 16px; margin-top: 32px; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #ddd; padding: 6px 8px; text-align: left; vertical-align: top; }
input { font: inherit; padding: 6px 8px; width: 320px; max-width: 100%; }
.numbers div { display: inline-block; margin-right: 32px; } .numbers b { display: block;
  font-size: 22px; } .wide { overflow-x: auto; }
"""


def write_page(store: Store) -> str:
    """Write the page; nothing on success, or a sentence when the file could not be written."""
    try:
        write_whole(hunt_folder() / PAGE, page_html(store).encode())
    except (OSError, BarsStoreError) as error:
        return f"The page of the hunt could not be written: {error}."
    return ""


def page_html(store: Store) -> str:
    ideas, hunts = store.ideas(), store.hunts()
    listed = summary.ranked(ideas)
    parts = [
        _part("Where the hunt stands", _lines(_standing(hunts, ideas))),
        _part("So far", _numbers(summary.funnel(ideas, hunts))),
        _part("What a hunt of this size can find", _lines(_can_find(hunts))),
        _part("All ideas", _ideas(listed)),
        _part("The machine checks itself", _lines(_checks(hunts, ideas))),
        _part("The map of what was searched", _wide(the_map(ideas).to_html(escape=True))),
        _part("What this cannot tell", _lines([*_missing(hunts), *LIMITS])),
    ]
    script = _SCRIPT.read_text(encoding="utf-8")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Edge hunt</title>'
        f"<style>{_STYLE}</style></head><body><h1>Edge hunt</h1>{''.join(parts)}"
        f"<script>{script}</script></body></html>"
    )


def _part(title: str, body: str) -> str:
    return f"<section><h2>{escape(title)}</h2>{body}</section>"


def _lines(lines: Sequence[str]) -> str:
    return "".join(f"<p>{escape(line)}</p>" for line in lines)


def _wide(table: str) -> str:
    return f'<div class="wide">{table}</div>'


def _numbers(numbers: Mapping[str, int]) -> str:
    cells = "".join(f"<div><b>{n}</b>{escape(name)}</div>" for name, n in numbers.items())
    return f'<div class="numbers">{cells}</div>'


def _standing(hunts: Sequence[dict], ideas: pd.DataFrame) -> list[str]:
    if not hunts:
        return [summary.NONE_YET]
    lines = [summary.hunt_line(hunt, ideas) for hunt in reversed(hunts)]
    return [*lines, f"More ideas would come from: {MORE}."]


def _missing(hunts: Sequence[dict]) -> list[str]:
    """What the lists of the grounds that were hunted do not hold."""
    found = [GROUNDS[name] for name in dict.fromkeys(hunt["ground"] for hunt in hunts)]
    lines = [ground.first for ground in found if ground.first]
    if not found or not all(ground.coins for ground in found):
        lines.append(f"Survivors: {SURVIVORS[0].lower()}{SURVIVORS[1:]}")
    return [*lines, *(f"Coins: {ground.about()}" for ground in found if ground.coins)]


def _can_find(hunts: Sequence[dict]) -> list[str]:
    return summary.newest_can_find(hunts) or ["No hunt has given out its second looks yet."]


# --- the table -------------------------------------------------------------------------------


def _search(idea: Mapping) -> str:
    if idea["error"]:
        return f"Its code raised an error: {idea['error']}"
    return (
        "not searched yet"
        if idea["state"] == WAITING
        else summary.percent(summary.own_cost(idea, "search"))
    )


def _second(idea: Mapping) -> str:
    if pd.isna(idea["look_p"]):
        return "none yet"
    low, high = summary.percent(idea["look_from"]), summary.percent(idea["look_to"])
    return f"{summary.percent(summary.own_cost(idea, 'look'))} ({low} to {high})"


def _row(idea: Mapping) -> list[object]:
    corrected = "" if pd.isna(idea["corrected"]) else summary.number(idea["corrected"])
    return [
        idea["number"],
        f"{idea['name']} ({idea['ground']})",
        f"{idea['why']} {summary.nobody_takes(idea)}",
        _search(idea),
        _second(idea),
        corrected,
        summary.next_words(idea),
    ]


def _ideas(listed: pd.DataFrame) -> str:
    table = pd.DataFrame([_row(row) for row in listed.to_dict("records")], columns=COLUMNS)
    # The browser needs the whole text, also of a long reason.
    with pd.option_context("display.max_colwidth", None):
        drawn = table.to_html(escape=True, index=False, table_id="ideas", border=0)
    box = (
        '<p><input id="filter" type="search" placeholder="Filter the ideas" '
        'aria-label="Filter the ideas"> <span id="note" role="status"></span></p>'
    )
    return f"{_lines((MEANING, HOW_READ))}{box}{_wide(drawn)}"


# --- the checks and the map ------------------------------------------------------------------


def _checks(hunts: Sequence[dict], ideas: pd.DataFrame) -> list[str]:
    lines = [f"Against luck only: {summary.tosses(ideas)}"]
    for hunt in reversed(hunts):
        effects = json.loads(hunt["facts"] or "{}").get("effects")
        if effects:
            said = "; ".join(f"{name} {summary.percent(v)}" for name, v in effects.items())
            # Coins had no market in 2005, and their list holds those that left.
            flatters = "" if GROUNDS[hunt["ground"]].coins else f" {FLATTERS}"
            lines.append(
                f"Known effects on the days of the second look ({hunt['ground']}, a year before "
                f"costs, beside the group): {said}.{flatters}"
            )
            break
    return [*lines, *_long_check()]


def _long_check() -> list[str]:
    """The date and the short sentence of the stored check of the whole machine."""
    try:
        text = CHECK.read_text(encoding="utf-8")
    except OSError:
        return ["The long check of the whole machine is not stored on this computer."]
    said = [line for line in text.splitlines() if line.startswith(("Date: ", "In short: "))]
    return [f"The long check of the whole machine. {' '.join(said)}"]


def the_map(ideas: pd.DataFrame) -> pd.DataFrame:
    """Kinds of idea down, grounds across: the tries and the last day read, or what is missing."""
    rows = [*FAMILIES, COIN_FAMILY, *outside.FAMILIES, PUBLISHED_FAMILY, *NOT_YET]
    grounds = list(GROUNDS)
    done = ideas[(ideas["maker"] != TOSS) & ideas["search_days"].notna()]
    last = done["look_last"].fillna(done["search_last"]).astype(str)
    count = pd.crosstab(done["family"], done["ground"]).reindex(
        index=rows, columns=grounds, fill_value=0
    )
    newest = pd.crosstab(done["family"], done["ground"], values=last, aggfunc="max").reindex(
        index=rows, columns=grounds
    )
    empty = {name: _no_data(name) for name in grounds}
    cells = {}
    for name in grounds:
        # Worked out once for a ground: for coins each of them reads a file.
        more = {} if empty[name] else _what_is_there(GROUNDS[name])
        cells[name] = [
            _cell(int(count.loc[row, name]), newest.loc[row, name], empty[name], more.get(row, ""))
            for row in rows
        ]
    return pd.DataFrame(cells, index=rows)


def _what_is_there(ground: Ground) -> dict[str, str]:
    """What the map adds for the kinds of idea that need more than the prices and the volume."""
    days, there = ground.days(), ground.frames()
    lost = [words for frame, words in NEEDS.items() if frame not in there]
    trades = f"no data yet: {', '.join(lost)}" if lost else ""
    more = {family: outside.cell(family, ground.coins, days) for family in outside.FAMILIES}
    return {COIN_FAMILY: trades, **more}


def _cell(tries: int, last: object, empty: str, more: str) -> str:
    if tries:
        said = f"{_tries(tries)}, last day {last}"
        return f"{said}. {more}" if more else said
    # Few years to search are no reason why nobody has looked; a missing file is one.
    return empty or (f"{NOBODY}. {more}" if more.startswith("This") else more or NOBODY)


def _tries(count: int) -> str:
    return f"{count} {'try' if count == 1 else 'tries'}"


def _no_data(ground: str) -> str:
    """What is missing before this ground can be searched, or nothing."""
    place = GROUNDS[ground]
    try:
        held = len(place.symbols())
    except BarsStoreError:
        if not place.coins:
            raise
        return "no data yet: the files of the coins are not on this computer"
    if held >= MIN_MARKETS:
        return ""
    said = place.held(held)
    return f"no data yet: {said[0].lower()}{said[1:]}, and {MIN_MARKETS} are needed"
