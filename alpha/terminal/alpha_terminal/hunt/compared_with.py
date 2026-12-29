"""What a second look was compared with, in words: the known effects and the followed ideas.

Every sentence is made from what the look stored about itself, for the page and for the text of one
idea. The corrected number reads only what these leave, so a good sum can stand beside a bad one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import pandas as pd

from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.hunt.summary import percent

HELD = ", followed)"  # in the name of each column of an idea that was followed at the look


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
