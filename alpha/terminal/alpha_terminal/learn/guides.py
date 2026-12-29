"""The short guide to ALPHA, whole or one part of it.

Prompt that leads here: "Show me the guide to ALPHA."

Why it is built this way: the guide is a text file, so a change to it needs no code. A test holds
that every prompt in it stands in the folder `tools` and that every page it names exists, so it
cannot send the owner to something that is gone.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from alpha_terminal.learn.cards import by_words
from alpha_terminal.text import MAX_TEXT, Reading

FILE = Path(__file__).with_name("guide.md")
FIRST_PROMPTS = "Five first prompts"


@cache
def _text() -> str:
    return FILE.read_text(encoding="utf-8").strip()


def parts(text: str) -> dict[str, str]:
    """The parts of a guide by their heading, in their order; what stands above them is left out."""
    found = {}
    for part in text.split("\n## ")[1:]:
        heading, _, body = part.partition("\n")
        found[heading.strip()] = body.strip()
    return found


def shown(text: str) -> str:
    """The guide as `guide()` prints it: whole, or its headings and first prompts when too long."""
    if len(text) <= MAX_TEXT:
        return text
    found = parts(text)
    asks = [f'- {heading}: print(guide("{heading}"))' for heading in found]
    return "\n".join(["The guide to ALPHA has these parts:", *asks, "", found[FIRST_PROMPTS]])


def guide(text: str = "") -> Reading:
    """The guide, or the one part whose heading has the most words of `text`."""
    said = " ".join(str(text).split()).casefold()
    if not said:
        return Reading(shown(_text()), {})
    found = parts(_text())
    heading = next((name for name in found if name.casefold() == said), None)
    heading = heading or by_words(said, {name: name for name in found})
    if heading is None:
        lines = ["The guide has no part on these words. Its parts are:", *(f"- {n}" for n in found)]
        return Reading("\n".join(lines), {})
    return Reading(f"{heading}\n\n{found[heading]}", {"part": heading})
