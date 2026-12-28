"""Plain words for what ALPHA shows: `explain` says what a line of a report means, `lesson` shows
why the checks are there."""

from alpha_terminal.learn.cards import card_for, cards
from alpha_terminal.learn.explained import explain
from alpha_terminal.learn.lessons import lesson
from alpha_terminal.learn.pages import write_cards

__all__ = ["card_for", "cards", "explain", "lesson", "write_cards"]
