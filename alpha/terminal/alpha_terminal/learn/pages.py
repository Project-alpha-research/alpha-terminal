"""The Notebook pages of the folder `Learn`.

Why it is built this way: the cards change only when ALPHA changes, so the daily scan may call this
every day and sends nothing on most of them. A page that the owner changed or deleted is
left alone (`own_pages.keep_page`).
"""

from __future__ import annotations

import textwrap

from alpha_terminal.learn.cards import cards
from alpha_terminal.notebook import Line, layout
from alpha_terminal.own_pages import keep_page, where
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi

FOLDER = "Learn"
INDEX = "learn-pages.json"
CARDS_PAGE = "Reading a result"
WRAP = 90  # characters; the height of a block follows its line breaks


def card_blocks() -> list[dict]:
    lines = [
        Line(CARDS_PAGE, 28, bold=True),
        Line('To see one on your own last run, ask: "Explain the worst fall on my last run."'),
    ]
    for card in cards():
        said = (f"Asks: {card.asks}", f"Read it: {card.read}", f"What can fool it: {card.fools}")
        lines.append(Line(card.title, 18, bold=True))
        lines.append(Line("\n".join(textwrap.fill(part, WRAP) for part in said)))
    return layout(lines)[0]


def write_cards(api: TerminalApi) -> str:
    """Keep the page "Reading a result" up to date, with every card, and say where it is."""
    action = keep_page(api, state_dir() / INDEX, "cards", CARDS_PAGE, FOLDER, card_blocks())
    return where(action, CARDS_PAGE, FOLDER)
