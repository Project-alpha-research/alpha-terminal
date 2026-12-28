"""What the owner can ask about one idea of the hunt, and its second look.

The search looks at the best idea of each group by itself. For any other idea the owner can ask for
the second look; it is counted and written in the same way, and an idea has only one.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.hunt import summary
from alpha_terminal.hunt.makers import GROUNDS
from alpha_terminal.hunt.page import write_page
from alpha_terminal.hunt.reading import HIGH_COST, LOW_COST
from alpha_terminal.hunt.second import Looker
from alpha_terminal.hunt.store import WAITING, Store, StoreError
from alpha_terminal.hunt.tried import FAILURES
from alpha_terminal.hunt.tries import append, count, facts_of, hash_of, look_row
from alpha_terminal.lab import LabError
from alpha_terminal.research.bars_store import BarsStoreError


def _find(store: Store, number: object) -> dict | str:
    try:
        number = int(number)
    except (TypeError, ValueError):
        return "Give the number of an idea, for example 12."
    listed = summary.ranked(store.ideas())
    found = listed[listed["number"] == number].to_dict("records")
    if found:
        return found[0] | {"of": len(listed)}
    if store.idea(number) is not None:
        return f"Number {number} is a coin toss, made to check the machine."
    return f"The edge hunt has no idea {number}. {'' if len(listed) else summary.NONE_YET}".strip()


def idea(number: int) -> str:
    """All that is stored about one idea, and why it stands where it stands."""
    try:
        store = Store()
        row = _find(store, number)
    except StoreError as error:
        return str(error)
    return row if isinstance(row, str) else _whole(row, store.told)


def _whole(row: dict, first: str) -> str:
    """The text of one idea on its own ground, with `first` before it."""
    return summary.whole([first, *_idea_lines(row)], grounds=[row["ground"]])


def _idea_lines(row: dict) -> list[str]:
    kind = "a ranking" if row["kind"] == "rank" else "a moment"
    words = GROUNDS[row["ground"]].words
    lines = [
        f"Idea {row['number']} of the edge hunt: {row['name']}, {words}, {kind}.",
        f"Why it may work: {row['why']}",
        summary.nobody_takes(row),
        summary.standing(row, row["of"]),
    ]
    if row["state"] == WAITING or row["error"]:
        return lines
    lines += [
        f"All sums are parts of the account a year, {summary.compared(row)}.",
        _stage_line("Search", row, "search"),
    ]
    if pd.notna(row["look_p"]):
        low, high = summary.percent(row["look_from"]), summary.percent(row["look_to"])
        lines += [
            _stage_line("Second look", row, "look"),
            f"Range of the second look after {row['cost']:.2f}% a side: {low} to {high} a year.",
            f"Beside known effects: {summary.known_words(row)}.",
            f"Corrected number, on what is left: {summary.number(row['corrected'])}. "
            "Of ideas with this number or a lower one, about that share is luck.",
        ]
    if not row["clean"]:
        lines.append("Written after second looks were known; paper days are the clean test.")
    return lines


def _stage_line(title: str, row: dict, stage: str) -> str:
    return (
        f"{title} ({int(row[f'{stage}_days'])} days to {row[f'{stage}_last']}): "
        f"{summary.percent(row[f'{stage}_before'])} before costs, "
        f"{summary.percent(row[f'{stage}_low_cost'])} after {LOW_COST:.2f}% a side, "
        f"{summary.percent(row[f'{stage}_high_cost'])} after {HIGH_COST:.2f}% a side; "
        f"{row[f'{stage}_trips']:.1f} round trips a year."
    )


def look(number: int) -> str:
    """Give one idea its second look now. An idea has one for ever; a repeat shows the first."""
    try:
        store = Store()
        row = _find(store, number)
        if isinstance(row, str):
            return row
        if pd.notna(row["look_p"]):
            had = "This idea had its second look already; the first number stays."
            return _whole(row, had)
        if row["state"] == WAITING or row["error"]:
            why = "Its code raised an error" if row["error"] else "There is no search number yet"
            return _whole(row, f"{why}, so there is no second look.")
        trouble = _look_now(store, row)
        return _whole(_find(store, number), trouble)
    except (StoreError, BarsStoreError, LabError) as error:
        return str(error)
    except FAILURES as error:
        return f"The second look could not be made: {type(error).__name__}: {error}."


def _look_now(store: Store, row: dict) -> str:
    hunt, ground = store.hunt(row["hunt"]), GROUNDS[row["ground"]]
    cut = pd.Timestamp(hunt["cut"])
    looker = Looker(store, ground.load(), ground, cut)
    looker.ask_lab([row])  # first: without an answer there is no look to count
    facts = facts_of(looker.searched.panel, looker.scores.panel, cut)
    # The search was counted when it was made; this counts it when that row is still missing.
    trouble = count(store, hunt)
    key = hash_of([row["key"]], "second look")
    trouble = append(hunt, "hunt_look", key, look_row(facts, [row["number"]])) or trouble
    looker.look(row, asked=True)
    store.safe_copy()
    return f"{trouble} {write_page(store)}".strip()
