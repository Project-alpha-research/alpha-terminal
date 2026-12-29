"""What the owner can ask of the edge hunt. Each call gives back a short text to quote as it is.

`start` makes the ideas and lets a program of its own do the work, so the chat is free at once and
the hunt goes on when the chat is closed. The search reads the years up to the cut and one half of
the markets. The rest is read once for each idea and counted. That is no reserved period: the owner
can ask for the second look of any idea, and every normal test goes on using all years.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import date, datetime

import pandas as pd

from alpha_terminal.hunt import bred, going, outside, summary, work
from alpha_terminal.hunt.grounds import ground_of
from alpha_terminal.hunt.makers import FAMILIES, GROUNDS, MORE, TOSS, Ground, left_out, make_ideas
from alpha_terminal.hunt.paper import followed_keys
from alpha_terminal.hunt.reading import CUT, HOLDS, MIN_MARKETS, half
from alpha_terminal.hunt.store import (
    DONE,
    SEARCHING,
    STOPPED,
    WAITING,
    Store,
    StoreError,
    hunt_folder,
)
from alpha_terminal.hunt.switches import usable
from alpha_terminal.hunt.tries import NOT_RECORDED
from alpha_terminal.research.bars_store import BarsStoreError

AT_ONCE_MINUTES = 30
SHOWN = 10
LOOKS_SHOWN = 60  # `run_python` keeps only the last 20,000 characters of a text
ASK = 'Ask: "How is the edge hunt going?"'
PAGE_LINE = "The page: ALPHA panel, Edge hunt."
# Seconds for one idea on one market and day, with its share of the second looks; and to begin.
_SECONDS_A_CELL, _SECONDS_TO_BEGIN = 3e-7, 20.0
_PROGRAM = "from alpha_terminal.cli import main; raise SystemExit(main(['hunt-step', '--all']))"


def start(
    ground: str,
    families: Sequence[str] | None = None,
    until: str | None = None,
    now: bool = False,
) -> str:
    """Start a hunt, or go on with it. `until` is the last day (YYYY-MM-DD) it may search.

    `families` limits it to some kinds of idea. Work of over 30 minutes waits for the night, unless
    `now` is True. "Go on with the edge hunt on stocks now, only the kinds calm, until 2027-01-05."
    is `start("stocks", ["calm"], until="2027-01-05", now=True)`: give all that the sentence names,
    because a start without the kinds adds all other ideas and one without the day removes it.
    """
    return _start(ground, families, until, now, CUT)


def _start(
    ground: str,
    families: Sequence[str] | None,
    until: str | None,
    now: bool,
    cut: pd.Timestamp,
) -> str:
    place = ground_of(ground)
    if place is None:
        return f"There is no ground named {ground}. The hunt knows: {', '.join(GROUNDS)}."
    chosen = _families(families)
    if isinstance(chosen, str):
        return chosen
    if until is not None and not _is_day(until):
        return 'Give the last day as "YYYY-MM-DD".'
    try:
        store, symbols, days = Store(), place.symbols(), len(place.days())
    except (StoreError, BarsStoreError) as error:
        return str(error)
    parts = _parts(place, symbols)
    if min(parts) < MIN_MARKETS:
        more = "" if place.coins else " Run a scan first (ALPHA panel, System)."
        held = place.held(len(symbols))
        return f"{held}, too few to rank them: each part needs {MIN_MARKETS}.{more}"
    try:
        hunt, new = _hunt_for(store, place, chosen, until, cut)
    except BarsStoreError as error:  # the shapes are made from the bars themselves
        return str(error)
    if hunt is None:
        return _all_searched(store, place, left_out(place, chosen))
    waiting = len(store.waiting(hunt, 1_000_000))
    minutes = (waiting * parts[0] * days * _SECONDS_A_CELL + _SECONDS_TO_BEGIN) / 60
    if bred.asked(chosen) and len(symbols) >= bred.MIN_MARKETS:
        ideas = (bred.KEPT + bred.KEPT_RANDOM) * len(HOLDS)
        minutes += ideas * parts[0] * days * _SECONDS_A_CELL / 60 + bred.minutes(parts[0], days)
    at_once = now or minutes < AT_ONCE_MINUTES
    # An old note would stand beside a program that has just begun. Tries that are not in the
    # ledger stay said until a step has written them.
    note = store.hunt(hunt)["note"] or ""
    note = note if NOT_RECORDED in note else None
    store.set_hunt(hunt, state=SEARCHING, night=int(not at_once), until=until, note=note)
    said = _start_words(store, place, hunt, parts, cut, _when(store, hunt, minutes), new)
    if at_once:
        _start_program()
    lines = [store.told, *said, left_out(place, chosen), ASK]
    return summary.whole(lines, (), PAGE_LINE, grounds=[place.name])


def _families(asked: Sequence[str] | None) -> tuple[str, ...] | str | None:
    if asked is None:
        return None
    asked = (asked,) if isinstance(asked, str) else tuple(asked)
    unknown = [name for name in asked if name not in FAMILIES]
    if unknown or not asked:
        return (
            f"There is no kind of idea named {', '.join(unknown) or 'nothing'}. "
            f"The hunt knows: {', '.join(FAMILIES)}."
        )
    return asked


def _is_day(text: str) -> bool:
    try:
        return date.fromisoformat(text).isoformat() == text
    except (TypeError, ValueError):
        return False


def _parts(ground: Ground, symbols: Sequence[str]) -> tuple[int, int]:
    if not ground.split_markets:
        return len(symbols), len(symbols)
    second = sum(half(symbol) for symbol in symbols)
    return len(symbols) - second, second


def _hunt_for(
    store: Store,
    ground: Ground,
    families: tuple[str, ...] | None,
    until: str | None,
    cut: pd.Timestamp,
) -> tuple[int | None, int]:
    """The open hunt on this ground or a new one, and how many ideas came new into it."""
    ideas = make_ideas(ground, store.search_view(), families)
    held = set(store.ideas()["key"])
    fresh = [idea for idea in ideas if idea.key not in held]
    open_ones = [h for h in store.hunts() if h["ground"] == ground.name and h["state"] != DONE]
    # Once the second looks are given out, new ideas are a hunt of their own.
    going = next((h["hunt"] for h in open_ones if h["chosen"] is None), None)
    # So are ideas that a hunt with a last day left behind.
    left = [
        h["hunt"]
        for h in store.hunts()
        if h["ground"] == ground.name and h["chosen"] is not None and store.waiting(h["hunt"], 1)
    ]
    breeds = bred.asked(families) and len(ground.symbols()) >= bred.MIN_MARKETS
    if going is None and (fresh or left or breeds):
        going = _new_hunt(store, ground, families, until, cut, SEARCHING)
    elif breeds:  # an open hunt takes the search in
        asked = json.loads(store.hunt(going)["families"] or "null") or FAMILIES
        store.set_hunt(going, families=json.dumps(list(dict.fromkeys([*asked, *families]))))
    for old in left:
        store.hand_over(old, going)
    if fresh or left or breeds:
        return going, store.put(fresh, going)
    return (open_ones[0]["hunt"] if open_ones else None), 0


def _new_hunt(
    store: Store,
    ground: Ground,
    families: tuple[str, ...] | None,
    until: str | None,
    cut: pd.Timestamp,
    state: str,
) -> int:
    return store.new_hunt(
        ground=ground.name,
        families=json.dumps(families),
        until=until,
        cut=f"{cut:%Y-%m-%d}",
        split_markets=int(ground.split_markets),
        night=0,
        made=datetime.now().isoformat(timespec="minutes"),
        state=state,
    )


def hunt_for_more(store: Store, ground: Ground, cut: pd.Timestamp) -> int:
    """The hunt that one more idea goes into; a new one waits until `start` lets it work.

    Else each of 15 ideas added one by one would be a hunt, and its best would get a second look.
    """
    for hunt in store.hunts():
        if hunt["ground"] == ground.name and hunt["state"] != DONE and hunt["chosen"] is None:
            return hunt["hunt"]
    return _new_hunt(store, ground, None, None, cut, STOPPED)


def _start_program() -> None:
    """The steps, in a program that lives on when this one ends."""
    folder = hunt_folder()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "step.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-c", _PROGRAM],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def _when(store: Store, hunt: int, minutes: float) -> str:
    """How long the search takes and when it begins, as far as it can be seen now."""
    hunts, mine = store.hunts(), store.hunt(hunt)
    about = max(1, round(minutes))
    takes = f"The search takes about {about} {'minute' if about == 1 else 'minutes'} and"
    if mine["night"]:
        return f"{takes} may start from 22:00, because the work is long. {going.who_goes_on(mine)}"
    if waits := work.waits_for_memory():
        return f"{takes} waits for memory. {waits} {going.who_goes_on(mine)}"
    first = going.can_work(hunts, going.is_night())[0]["hunt"]
    return f"{takes} {'starts now' if first == hunt else f'comes after hunt {first}'}."


def _start_words(
    store: Store,
    ground: Ground,
    hunt: int,
    parts: tuple[int, int],
    cut: pd.Timestamp,
    when: str,
    new: int,
) -> list[str]:
    ideas = store.ideas(hunt)
    real, waiting = ideas[ideas["maker"] != TOSS], ideas[ideas["state"] == WAITING]
    tosses = len(ideas) - len(real)
    lines = [
        f"I have {len(real)} ideas for {ground.words}, "
        f"and {tosses} coin tosses to check the machine."
    ]
    if new < len(ideas):
        lines.append(f"The hunt goes on where it was: {len(waiting)} of them are left to search.")
    lines += [
        when,
        f"Search: the days up to {cut:%Y-%m-%d} on {parts[0]} {ground.words}. "
        f"Second look: the days since on {parts[1]} {ground.words}, once for each idea "
        f"({ground.split}).",
        f"Costs: {ground.cost:.2f}% a side. Every idea counts as a try in the run ledger, and all "
        "of them stay in the list. A coin toss is no try: it can never be chosen.",
        "This is no reserved period: a normal test goes on using all years up to today.",
        usable()[1],
        outside.usable(ground.coins)[1],
    ]
    return lines


def _all_searched(store: Store, ground: Ground, missing: str) -> str:
    return summary.whole(
        [
            store.told,
            f"All ideas I can make for {ground.words} are searched. More would come from: {MORE}.",
            missing,
            ASK,
        ],
        (),
        PAGE_LINE,
        grounds=[ground.name],
    )


# --- how it goes -----------------------------------------------------------------------------


def status() -> str:
    """How far the hunt is, what it can find, the check of the machine and the ideas: every
    second look, and the best of the rest."""
    try:
        store = Store()
        hunts, ideas = store.hunts(), store.ideas()
    except StoreError as error:
        return str(error)
    if not hunts:
        return f"{store.told}\n{summary.NONE_YET}".strip()
    now = going.now_words(hunts)
    top = [summary.hunt_line(hunt, ideas, now.get(hunt["hunt"], "")) for hunt in hunts[-3:]]
    followed, trouble = followed_keys()
    numbers = summary.funnel(ideas, hunts, followed)
    steps = [f"{count} {name}" for name, count in numbers.items()]
    lines = [
        store.told,
        *top,
        f"All hunts: {', '.join(steps)}.",
        summary.compared_words(hunts[-1], ideas),
        trouble,
        *summary.newest_can_find(hunts),
        summary.tosses(ideas),
        summary.still_changing(hunts, ideas),
    ]
    listed = summary.ranked(ideas)
    lines += [summary.error_words(listed), *_look_lines(summary.second_looks(listed))]
    best = summary.best_of_the_rest(listed).head(SHOWN)
    rest = [_row_line(row) for row in best.to_dict("records")]
    if rest:  # one item, so that the heading never stands alone and is not counted
        rest[0] = f"Without a second look, the best of the search:\n{rest[0]}"
    grounds = list(dict.fromkeys(hunt["ground"] for hunt in hunts))
    return summary.whole(lines, rest, PAGE_LINE, grounds=grounds)


def _look_lines(looks: pd.DataFrame) -> list[str]:
    if looks.empty:
        return []
    lines = [f"All {len(looks)} second looks, the smallest corrected number first:"]
    lines += [_row_line(row) for row in looks.head(LOOKS_SHOWN).to_dict("records")]
    if (left := len(looks) - LOOKS_SHOWN) > 0:
        smallest = summary.number(looks["corrected"].iloc[LOOKS_SHOWN])
        many = "looks have" if left > 1 else "look has"
        they = "they are" if left > 1 else "it is"
        lines.append(
            f"{left} more second {many} a corrected number of {smallest} or more; "
            f"{they} on the page."
        )
    return lines


def _row_line(row: dict) -> str:
    said = f"{row['number']}. {row['name']} ({row['ground']}): "
    said += f"search {summary.percent(summary.own_cost(row, 'search'))} a year"
    if pd.notna(row["look_p"]):
        said += (
            f", second look {summary.percent(summary.own_cost(row, 'look'))}, corrected number "
            f"{summary.number(row['corrected'])}"
        )
    return f"{said}{summary.behind_words(row)}."


def stop() -> str:
    """Stop the open hunts after the batch they work on. Nothing is lost."""
    try:
        store = Store()
        going = [hunt for hunt in store.hunts() if hunt["state"] == SEARCHING]
        for hunt in going:
            store.set_hunt(hunt["hunt"], state=STOPPED)
    except StoreError as error:
        return str(error)
    if not going:
        return "No edge hunt is going on."
    names = " and ".join(hunt["ground"] for hunt in going)
    return (
        f"The hunt on {names} stops; a step that works now ends after the ideas it has. "
        "Start it again to go on."
    )
