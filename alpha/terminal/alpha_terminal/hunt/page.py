"""The page of the hunt: every idea with its reason, also those that led to nothing, and the map.

Why one file: it is written by the last step and only read afterwards, so it opens at once while a
hunt works, and nothing on it comes from outside. The package `itables` puts DataTables, with all it
needs, into the file: the owner sorts, filters and turns the pages of some thousand ideas. It
escapes every text, because an idea's name and reason can come from a model or a paper. No colour
and no grade stands beside a finding, and no line is drawn: the order the page opens in is ours, and
look-alikes stand together in it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path

import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.hunt import summary
from alpha_terminal.hunt.makers import GROUNDS, MORE, NOT_YET, TOSS
from alpha_terminal.hunt.paper import followed_keys
from alpha_terminal.hunt.published import FAMILY as PUBLISHED_FAMILY
from alpha_terminal.hunt.published import WRITTEN_FAMILY
from alpha_terminal.hunt.reading import HIGH_COST, MIN_MARKETS
from alpha_terminal.hunt.signals import FAMILIES
from alpha_terminal.hunt.store import SEARCHING, WAITING, Store, StoreError, hunt_folder
from alpha_terminal.research.bars_store import BarsStoreError

PAGE = "page.html"
CHECK = Path(__file__).resolve().parents[3] / "docs" / "hunt-check.md"
COLUMNS = [
    "Number",
    "Name",
    "Reason",
    "Search, a year after costs",
    "Second look, a year after costs",
    "Corrected number",
    "What to say next",
    "How it did",
]
# Hidden columns by which the browser sorts the texts of the table, and where an empty cell goes: a
# missing gain is below every gain, a missing corrected number above every number.
_SORT_BY = {"search": (3, -99.0), "second": (4, -99.0), "corrected": (5, 99.0)}
_PAGE_ROWS = 50
# The table is long, so what stands below it has a link at the top.
_LINKS = (
    '<p><a href="#checks">The machine checks itself</a> · '
    '<a href="#map">The map of what was searched</a></p>'
)
NOBODY = "nobody has looked"
MEANING = (
    "Corrected number 8% means: of ideas with this number or a lower one, about 8 in 100 are luck. "
    "In our trials it was nearer 13, and up to 26 when good ideas are rare. No line is drawn; "
    "every idea is in the table."
)
HOW_READ = (
    "The search and the second look say what an idea earned beside its own group of markets. The "
    "corrected number reads only the part of the second look that four known effects do not "
    "explain, so a high sum can stand beside a high number. An idea that you follow counts as "
    "known for the looks that come after it."
)
LIMITS = (
    "Small edges: most of them are too small to be seen in the years we have.",
    f"Survivors: {summary.SURVIVORS[0].lower()}{summary.SURVIVORS[1:]}",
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
.dt-search input { font: inherit; padding: 6px 8px; width: 320px; max-width: 100%; }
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


def refresh_page() -> str:
    """The page once more after a follow has ended, when there is a page; what `write_page` says."""
    if not (hunt_folder() / PAGE).exists():
        return ""
    try:
        return write_page(Store())
    except StoreError as error:
        return f"The page of the hunt could not be written: {error}"


def page_html(store: Store) -> str:
    ideas, hunts = store.ideas(), store.hunts()
    listed = summary.ranked(ideas)
    followed, trouble = followed_keys()
    so_far = _numbers(summary.funnel(ideas, hunts, followed))
    parts = [
        _part("Where the hunt stands", _lines(_standing(hunts, ideas))),
        _part("So far", so_far + _lines([trouble] if trouble else [])),
        _part("What a hunt of this size can find", _lines(_can_find(hunts))),
        _part("All ideas", _ideas(listed)),
        _part("The machine checks itself", _lines(_checks(hunts, ideas)), "checks"),
        _part("The map of what was searched", _wide(the_map(ideas).to_html(escape=True)), "map"),
        _part("What this cannot tell", _lines(LIMITS)),
    ]
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Edge hunt</title>'
        f"<style>{_STYLE}</style></head><body><h1>Edge hunt</h1>{_LINKS}{''.join(parts)}"
        "</body></html>"
    )


def not_yet() -> str:
    """What to say while a hunt was started and no page is written; nothing without a hunt."""
    if not (hunt_folder() / "hunt.db").exists():
        return ""  # to open the store would make it
    try:
        store = Store()
        hunts = store.hunts()
        if not hunts:
            return ""
        hunt = next((row for row in hunts if row["state"] == SEARCHING), hunts[-1])
        ideas = store.ideas(hunt["hunt"])
    except StoreError as error:
        return str(error)
    done = int((ideas["state"] != WAITING).sum())
    # A note says why the last step ended, and a hunt for the night has not begun before its first.
    if hunt["state"] == SEARCHING and not hunt["note"] and (done or not hunt["night"]):
        return (
            f"The first hunt is at work: {done} of {len(ideas)} ideas. "
            "This page comes at the end of its first step."
        )
    return f"There is no page of the edge hunt yet. {summary.hunt_line(hunt, ideas)}"


def _part(title: str, body: str, anchor: str = "") -> str:
    name = f' id="{anchor}"' if anchor else ""
    return f"<section{name}><h2>{escape(title)}</h2>{body}</section>"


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


def _can_find(hunts: Sequence[dict]) -> list[str]:
    return summary.newest_can_find(hunts) or ["No hunt has given out its second looks yet."]


# --- the table -------------------------------------------------------------------------------


def _own(idea: Mapping, stage: str) -> object:
    return idea[f"{stage}_{'high' if idea['cost'] == HIGH_COST else 'low'}_cost"]


def _search(idea: Mapping) -> str:
    if idea["error"]:
        return f"Its code raised an error: {idea['error']}"
    return "not searched yet" if idea["state"] == WAITING else summary.percent(_own(idea, "search"))


def _second(idea: Mapping) -> str:
    if pd.isna(idea["look_p"]):
        return "none yet"
    low, high = summary.percent(idea["look_from"]), summary.percent(idea["look_to"])
    return f"{summary.percent(_own(idea, 'look'))} ({low} to {high})"


def _row(idea: Mapping, ideas: int) -> list[object]:
    corrected = "" if pd.isna(idea["corrected"]) else summary.number(idea["corrected"])
    return [
        idea["number"],
        f"{idea['name']} ({idea['ground']})",
        f"{idea['why']} {summary.nobody_takes(idea)} {idea['flag']}".strip(),
        _search(idea),
        _second(idea),
        corrected,
        summary.next_words(idea),
        summary.standing(idea, ideas),
    ]


def _sort_values(idea: Mapping) -> list[float]:
    values = _own(idea, "search"), _own(idea, "look"), idea["corrected"]
    empty = (instead for _, instead in _SORT_BY.values())
    return [other if pd.isna(v) else float(v) for v, other in zip(values, empty, strict=True)]


def _ideas(listed: pd.DataFrame) -> str:
    import itables.options
    from itables.javascript import generate_init_offline_itables_html, to_html_datatable

    rows = [[*_row(row, len(listed)), *_sort_values(row)] for row in listed.to_dict("records")]
    table = pd.DataFrame(rows, columns=[*COLUMNS, *_SORT_BY])
    hidden = range(len(COLUMNS), table.shape[1])
    drawn = to_html_datatable(
        table,
        table_id="ideas",
        connected=False,
        maxBytes=0,  # itables leaves out rows of a table over 64 KB; every idea must be in it
        showIndex=False,
        display_logo_when_loading=False,
        text_in_header_can_be_selected=False,  # else only the small arrows sort, not the words
        classes="compact",
        style="width:100%",
        pageLength=_PAGE_ROWS,
        lengthMenu=[_PAGE_ROWS, 200, {"label": "all", "value": -1}],
        language={"search": "Filter the ideas:", "lengthMenu": "_MENU_ ideas on a page"},
        columnDefs=[
            {"targets": shown, "orderData": at}
            for (shown, _), at in zip(_SORT_BY.values(), hidden, strict=True)
        ]
        + [{"targets": list(hidden), "visible": False, "searchable": False}],
    )
    program = generate_init_offline_itables_html(itables.options.dt_bundle)
    return f"{_lines((MEANING, HOW_READ))}{program}{_wide(drawn)}"


# --- the checks and the map ------------------------------------------------------------------


def _checks(hunts: Sequence[dict], ideas: pd.DataFrame) -> list[str]:
    lines = [f"Against luck only: {summary.tosses(ideas)}"]
    for hunt in reversed(hunts):
        effects = json.loads(hunt["facts"] or "{}").get("effects")
        if effects:
            said = "; ".join(f"{name} {summary.percent(v)}" for name, v in effects.items())
            lines.append(
                f"Known effects on the days of the second look ({hunt['ground']}, a year before "
                f"costs, beside the group): {said}. Little money traded: this effect has been gone "
                "since about 2005, so a high number shows how much today's list flatters."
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
    rows, grounds = [*FAMILIES, PUBLISHED_FAMILY, WRITTEN_FAMILY, *NOT_YET], list(GROUNDS)
    done = ideas[(ideas["maker"] != TOSS) & ideas["search_days"].notna()]
    last = done["look_last"].fillna(done["search_last"]).astype(str)
    count = pd.crosstab(done["family"], done["ground"]).reindex(
        index=rows, columns=grounds, fill_value=0
    )
    newest = pd.crosstab(done["family"], done["ground"], values=last, aggfunc="max").reindex(
        index=rows, columns=grounds
    )
    empty = {name: _no_data(name) for name in grounds}
    cells = {
        name: [
            f"{_tries(count.loc[row, name])}, last day {newest.loc[row, name]}"
            if count.loc[row, name]
            else empty[name] or NOBODY
            for row in rows
        ]
        for name in grounds
    }
    return pd.DataFrame(cells, index=rows)


def _tries(count: int) -> str:
    return f"{count} {'try' if count == 1 else 'tries'}"


def _no_data(ground: str) -> str:
    """What is missing before this ground can be searched, or nothing."""
    held = len(GROUNDS[ground].symbols())
    if held >= MIN_MARKETS:
        return ""
    return f"no data yet: the bars library holds {held} {ground}, and {MIN_MARKETS} are needed"
