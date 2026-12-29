"""Plain words for what ALPHA shows: `explain` says what a line of a report means, `lesson` shows
why the checks are there, and `guide` says where things are."""

from alpha_terminal.learn.cards import card_for, cards
from alpha_terminal.learn.explained import explain
from alpha_terminal.learn.guides import guide
from alpha_terminal.learn.lessons import lesson
from alpha_terminal.learn.pages import write_cards, write_pages

__all__ = ["card_for", "cards", "explain", "guide", "lesson", "write_cards", "write_pages"]
