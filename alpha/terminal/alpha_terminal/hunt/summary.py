"""What the stored numbers of the hunt say, in words: the same for the texts and for the page.

Nothing here reads a price or writes a file. It sorts and counts the rows of the store, and every
sentence is made from a number that stands in them. No corrected number is given on a plain return:
it is always on what known effects leave.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_terminal.hunt.correct import COMPARED, COUNT_AT, chance, corrected
from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.hunt.makers import TOSS
from alpha_terminal.hunt.reading import HIGH_COST, LOW_COST
from alpha_terminal.hunt.signals import NONE
from alpha_terminal.hunt.store import DONE, SEARCHING, STOPPED, WAITING
from alpha_terminal.text import fit

SIZES = (0.5, 0.8, 1.2)
NONE_YET = 'No edge hunt was started yet. Say: "Hunt for edges in stocks."'
HELD = ", followed)"  # in the name of each column of an idea that was followed at the look
KNOWN_YEARS = "These years are known to whoever wrote the rule, so only paper days are clean."


def foot(*grounds: str) -> str:
    """What every text ends with: what is missing from the grounds it speaks of."""
    said = dict.fromkeys(GROUNDS[name].about() for name in grounds or ("stocks",))
    return " ".join([*said, KNOWN_YEARS])


def nobody_takes(idea: Mapping) -> str:
    """Why others leave the idea alone; one without such a reason says so in plain words."""
    other = idea["other_side"]
    return f"Why nobody takes it: {'no reason is known' if other == NONE else other}."


def percent(value: object) -> str:
    return "none" if pd.isna(value) else f"{float(value) * 100:+.1f}%"


def own_cost(idea: Mapping, stage: str) -> object:
    """The sum a year of the search or the look, after the cost of the idea's own ground."""
    return idea[f"{stage}_{'high' if idea['cost'] == HIGH_COST else 'low'}_cost"]


def number(value: float) -> str:
    """A corrected number as a percent, with one place where it is small; never as a plain 0."""
    if value < 0.0005:
        return "under 0.1%"
    return f"{value * 100:.1f}%" if value < 0.1 else f"{value * 100:.0f}%"


def _chosen(hunt: Mapping, ideas: pd.DataFrame) -> pd.DataFrame:
    """The ideas a hunt chose for a second look; `waits` says that this look is still to come."""
    chosen = ideas[ideas["number"].isin(json.loads(hunt["chosen"] or "[]"))]
    return chosen.assign(waits=chosen["look_p"].isna() & chosen["error"].isna())


def ranked(ideas: pd.DataFrame, hunts: Sequence[Mapping] = ()) -> pd.DataFrame:
    """All ideas but the coin tosses, with `corrected` and their place in the list.

    One correction over all second looks ever made, clean and marked ideas apart. Second looks come
    first, the smallest corrected number on top; the rest follow by their search. Look-alikes stand
    behind the best of their group, and `twin` is the one of them that had a second look. `group`
    numbers the groups, and `behind` counts the others of its group without a second look. `to_come`
    is the one of the group that waits for its look; only `hunts` can tell it. An idea with an error
    is at the end and still in the list.
    """
    found = ideas[ideas["maker"] != TOSS].copy()
    looked = found["look_p"].notna()
    for words in ("error", "flag"):
        found[words] = found[words].astype(object).where(found[words].notna(), "")
    found["corrected"] = np.nan
    found.loc[looked, "corrected"] = corrected(
        found.loc[looked, "look_p"].astype(float), found.loc[looked, "clean"].astype(bool)
    )
    order = ["corrected", "look_t", "search_t", "number"]
    found = found.sort_values(order, ascending=[True, False, False, True], na_position="last")
    own = found["ground"].astype(str) + "|" + found["hunt"].astype(str) + "|"
    group = own + found["search_group"].astype("object").where(
        found["search_group"].notna(), "alone " + found["number"].astype(str)
    ).astype(str)
    twins = found.loc[looked, "number"].groupby(group[looked]).first()
    found["twin"] = group.map(twins).astype(float)
    chosen = [_chosen(hunt, ideas) for hunt in hunts]
    waits = {number for each in chosen for number in each.loc[each["waits"], "number"]}
    to_come = found.loc[found["number"].isin(waits), "number"].groupby(group).first()
    found["to_come"] = group.map(to_come).astype(float)
    found["group"] = group.map({name: i for i, name in enumerate(dict.fromkeys(group))})
    # Counted here, on the whole list: a column put on an empty choice of rows would add rows.
    found["behind"] = (~looked).groupby(found["group"]).transform("sum") - ~looked
    found = found.sort_values("group", kind="stable")
    return found.assign(place=range(1, len(found) + 1)).reset_index(drop=True)


def second_looks(listed: pd.DataFrame) -> pd.DataFrame:
    """The ideas of `ranked` that had a second look, the smallest corrected number first."""
    return listed[listed["look_p"].notna()].sort_values(["corrected", "place"])


def best_of_the_rest(listed: pd.DataFrame) -> pd.DataFrame:
    """The best searched idea of each group of `ranked` in which none had a second look."""
    there = (listed["state"] != WAITING) & (listed["error"] == "") & listed["twin"].isna()
    return listed[there].drop_duplicates("group")


def behind_words(row: Mapping) -> str:
    """How many look-alikes stand behind a row of the two lists above, or behind which it stands."""
    if pd.notna(row["look_p"]) and row["twin"] != row["number"]:
        return f"; a look-alike of idea {int(row['twin'])}"
    said = ""
    if row["behind"]:
        many = "look-alike stands" if row["behind"] == 1 else "look-alikes stand"
        said = f"; {row['behind']} {many} behind it"
    if pd.isna(row["look_p"]) and pd.notna(row["look_twin"]):
        said += f"; a look-alike of idea {int(row['look_twin'])}, which had the second look"
    return said


def error_words(listed: pd.DataFrame) -> str:
    wrong = listed.loc[listed["error"] != "", "number"]
    if len(wrong) == 1:
        return f"Idea {wrong.iloc[0]} has an error in its code."
    if len(wrong):
        return f"{len(wrong)} ideas have an error in their code; they are at the end of the page."
    return ""


def funnel(
    ideas: pd.DataFrame, hunts: Sequence[Mapping], followed: Collection[str] | None
) -> dict[str, int]:
    """The five numbers. The coin tosses are not among them.

    `followed` holds the keys of the ideas that are followed now; with None, which says that nobody
    knows, that number is left out.
    """
    real = ideas[ideas["maker"] != TOSS]
    numbers = {
        "ideas made": len(real),
        "searched": int((real["state"] != WAITING).sum()),
        "groups of look-alikes": sum(int(hunt["alike"] or 0) for hunt in hunts),
        "second looks": int(real["look_p"].notna().sum()),
    }
    if followed is not None:
        numbers["followed"] = int(real["key"].isin(list(followed)).sum())
    return numbers


def tosses(ideas: pd.DataFrame) -> str:
    """The check of the machine: against luck only."""
    p = ideas.loc[(ideas["maker"] == TOSS) & ideas["look_p"].notna(), "look_p"].astype(float)
    if p.empty:
        return "The coin tosses had no second look yet."
    return (
        f"Of {len(p)} coin tosses, {int((p < 0.05).sum())} looked better than 1 in 20 luck; "
        f"about {round(len(p) / 20)} are expected."
    )


def can_find(groups: int, looks: int, years: tuple[float, float], halves: bool) -> list[str]:
    """What a hunt of this size can name, and how often it names something that is only luck."""
    if not groups or not looks or min(years) <= 0:
        return []
    shares = [(size, *chance(size, groups, looks, years, halves)) for size in SIZES]
    lines = [
        f"about {named * 100:.0f} would name an edge of Sharpe {size}" for size, named, _ in shares
    ]
    false = max(luck for _, _, luck in shares)
    return [
        f"Of 100 hunts of this size, {'; '.join(reversed(lines))}.",
        f"About {false * 100:.0f} of them would also name something that is only luck.",
        "Sharpe means a year, after costs, and only what known effects do not explain; an edge "
        "that is partly a known effect is named less often. To name means a corrected number of "
        f"{COUNT_AT * 100:.0f}% or less.",
    ]


def still_changing(hunts: Sequence[Mapping], ideas: pd.DataFrame) -> str:
    """How many chosen second looks are made, while one is to come; nothing after the last.

    One correction goes over the looks of all hunts, so an open look of any hunt moves them all.
    """
    made = of = 0
    for hunt in hunts:
        chosen = _chosen(hunt, ideas)
        if chosen["waits"].any():
            made, of = made + int(chosen["look_p"].notna().sum()), of + len(chosen)
    if not of:
        return ""
    return (
        f"{made} of {of} second looks are made; the corrected numbers change until all are there."
    )


def hunt_line(hunt: dict, ideas: pd.DataFrame, going: str) -> str:
    """How far a hunt is. `going` is what is said of one that is not at its end: see `going.py`."""
    mine = ideas[(ideas["hunt"] == hunt["hunt"])]
    done = int((mine["state"] != WAITING).sum())
    words = {
        SEARCHING: going,
        STOPPED: "It was stopped; start it again and it goes on.",
        DONE: "It is at its end.",
    }[hunt["state"]]
    if hunt["state"] == STOPPED and not hunt["last_step"] and not done:
        words = "No step of it has worked yet; start it and it goes on."
    at = f" ({hunt['last_step'].replace('T', ' ')})" if hunt["last_step"] else ""
    note = f" Last step{at}: {hunt['note']}" if hunt["note"] and hunt["state"] != DONE else ""
    if hunt["note"] and "Not recorded" in hunt["note"] and not note:
        note = f" {hunt['note']}"
    return (
        f"Hunt {hunt['hunt']} on {GROUNDS[hunt['ground']].words}: {done} of {len(mine)} ideas "
        f"searched, coin tosses included. {words}{note}"
    )


def compared_words(hunt: Mapping, ideas: pd.DataFrame) -> str:
    """A sentence when a hunt was too large to hold every pair of its ideas beside each other."""
    mine = ideas[(ideas["hunt"] == hunt["hunt"]) & (ideas["maker"] != TOSS)]
    if hunt["chosen"] is None or int(mine["search_sharpe"].notna().sum()) <= COMPARED:
        return ""
    return (
        f"Look-alikes were found among the {COMPARED:,} ideas of hunt {hunt['hunt']} that stand "
        "highest in the search."
    )


def newest_can_find(hunts: Sequence[dict]) -> list[str]:
    """For the newest hunt that gave out second looks, and which one that is.

    A hunt whose groups all had their look before gives none, and says nothing about its size.
    """
    for hunt in reversed(hunts):
        looks = len(json.loads(hunt["chosen"] or "[]"))
        if looks and hunt["facts"]:
            facts = json.loads(hunt["facts"])
            years = facts["search_years"], facts["look_years"]
            groups = hunt["alike"]
            which = (
                f"Hunt {hunt['hunt']} on {GROUNDS[hunt['ground']].words}: "
                f"{groups} {'group' if groups == 1 else 'groups'} of look-alikes, "
                f"{looks} second {'look' if looks == 1 else 'looks'}."
            )
            return [which, *can_find(groups, looks, years, bool(hunt["split_markets"]))]
    return []


def compared(idea: Mapping) -> str:
    if idea["against"] == "average":
        return "beside holding the whole group all the time"
    return "beside the same money in the whole group on the same days"


def known_words(idea: Mapping) -> str:
    """What the known effects explain of the second look."""
    if idea["look_explained"] >= 1:
        return f"fully explained by {idea['look_by']}"
    ideas = " and the ideas you followed" if any(HELD in name for name in columns_of(idea)) else ""
    share = (
        f"known effects{ideas} explain {max(0.0, idea['look_explained']) * 100:.0f}% of its moves"
    )
    return f"{share}, most of it {idea['look_by']}" if idea["look_by"] else share


def left_words(idea: Mapping) -> str:
    """Why a good sum can have a bad corrected number, or the other way round; two sentences."""
    known = known_words(idea)
    if idea["look_explained"] >= 1:
        return f"It is {known}."
    left = idea["look_left"] * (365 if GROUNDS[idea["ground"]].coins else 252)
    return (
        f"{known[0].upper()}{known[1:]}. What they leave earned {percent(left)} a year; "
        "the corrected number reads only this."
    )


def columns_of(idea: Mapping) -> list[str]:
    """What the second look was set against, by name; empty without a look."""
    return json.loads(idea["look_known"]) if pd.notna(idea["look_known"]) else []


def _part_words(held: Mapping, days: int) -> list[str]:
    """The followed ideas with returns for a part of the look, and on which days it was read."""
    said, asked, told = [], [], False
    for name, count, asks in held.get("parts", []):  # a look from before has no such field
        said.append(f'"{name}" has returns for {count:,} of these {days:,} days.')
        if asks:
            asked.append(f'"{name}"')
            if count == held["read_on"]:
                said[-1] += " What is left is read on those days only."
                told = True
    if asked and not told:
        only = f"What is left is read only on the {held['read_on']:,} days that"
        said.append(f"{only} {' and '.join(asked)} share.")
    return said


def held_words(idea: Mapping) -> str:
    """Which followed ideas the second look was compared with; nothing for an older look."""
    if pd.isna(idea["look_held"]):
        return ""
    held = json.loads(idea["look_held"])
    there, missing = held["compared"], held["missing"]
    every, other = there + len(missing), "other " if held["itself"] else ""
    said = "Compared with four known effects"
    if not every:
        return f"{said}; you followed no {other}idea then."
    ideas = f"{every} {other}{'idea' if every == 1 else 'ideas'} you followed then"
    parts = _part_words(held, int(idea["look_days"]))
    if not missing:
        return " ".join([f"{said} and the {ideas}.", *parts])
    said += f" and {there} of the {ideas}." if there else " only."
    names: dict[str, list[str]] = {}
    for name, why in missing:  # one lost ground is one reason for all its ideas
        names.setdefault(why, []).append(f'"{name}"')
    lost = [f"Not compared with {', '.join(n)}: {w}." for w, n in names.items()]
    return " ".join([said, *parts, *lost])


def standing(idea: Mapping, ideas: int) -> str:
    """One sentence on why the idea stands where it stands, made from its own numbers."""
    place = f"Place {int(idea['place'])} of {ideas}."
    if pd.notna(idea["error"]) and idea["error"]:
        return f"{place} Its code raised an error, so there is no number: {idea['error']}"
    if idea["state"] == WAITING:
        return f"{place} It is not searched yet."
    if pd.notna(idea["look_p"]):
        low, high = idea["look_from"], idea["look_to"]
        said = f"{place} Second look: {percent(idea['look_low_cost'])} a year"
        if idea["cost"] == HIGH_COST:
            said = f"{place} Second look: {percent(idea['look_high_cost'])} a year"
        said += f", range {percent(low)} to {percent(high)}."
        if low <= 0 <= high:
            said += " This cannot be told apart from nothing."
        return said
    if idea["to_come"] == idea["number"]:
        return f"{place} It is chosen for a second look, and this look is not made yet."
    if not idea["search_days"]:
        return f"{place} No money ever went in: there are too few bars for it."
    before, own = idea["search_before"], idea["search_low_cost"]
    pct = LOW_COST
    if idea["cost"] == HIGH_COST:
        own, pct = idea["search_high_cost"], HIGH_COST
    if before > 0 >= own:
        return (
            f"{place} Good before costs ({percent(before)} a year), below zero after {pct:.2f}% a "
            f"side. {idea['search_trips']:.0f} round trips a year."
        )
    if own <= 0:
        return f"{place} It earned less than its group in the search, also before costs."
    if pd.notna(idea["to_come"]):
        return (
            f"{place} Its look-alike, idea {int(idea['to_come'])}, is chosen for a second look, "
            "and this look is not made yet."
        )
    twin = idea["twin"] if pd.notna(idea["twin"]) else idea["look_twin"]  # of this hunt first
    if pd.notna(twin):
        return f"{place} Its look-alike, idea {int(twin)}, had the second look."
    if pd.isna(idea["search_group"]):
        return (
            f"{place} It had no second look: they go out when the whole hunt is searched, among "
            f"only the {COMPARED:,} ideas that stand highest in its search."
        )
    return f"{place} No second look yet: the looks went to groups higher up."


def next_words(idea: Mapping, followed: Collection[str] | None) -> str:
    """What the owner can say next about this idea. `followed` is that of `funnel`."""
    if followed and idea["key"] in followed:
        return 'Ask: "What do my followed ideas do?"'
    name = f"idea {idea['number']} of the edge hunt"
    if idea["state"] == WAITING or idea["error"]:
        return f"Tell me about {name}."
    if pd.isna(idea["look_p"]):
        return f"Give {name} a second look."
    follow = "" if followed is None else f" Or: Follow {name} on paper."
    return f"Tell me about {name}.{follow}"


def whole(
    lines: Sequence[str], items: Sequence[str] = (), *last: str, grounds: Sequence[str] = ()
) -> str:
    """The lines that say something, the items that fit, and the end of every text, then `last`.

    What flatters one of the `grounds` most stands before everything else.
    """
    first = [GROUNDS[name].first for name in grounds]
    return fit(
        [line for line in (*first, *lines) if line],
        items,
        [foot(*grounds), *last],
        left_out=lambda count: f"{count} more did not fit in this text." if count else "",
    )
