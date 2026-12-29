"""A saved idea followed on paper: what it does on days that did not exist when it was tested.

This is the one honest confirmation of an idea, so what was seen on a day is written down once, in
an append-only journal (`alpha_terminal/journal.py`), and never corrected in place. It is paper
only: no order is sent, and nothing here imports code that could send one. `replay.py` reruns a
stored script, `start.py` starts and ends a follow and a challenger beside it, `book.py` updates
them, `show.py` prints them, `table.py` puts them on Home, and `losing.py` reruns one for the
questions why it loses (`why_losing`) and what kind of trouble it has (`follow_health`).
`missing.py` finds the days that a follow should have and has not. A find of the edge hunt is
followed in the same journal; `alpha_terminal.hunt.pick` starts it.
"""

from __future__ import annotations

from alpha_terminal.follow.book import update_follows
from alpha_terminal.follow.show import followed
from alpha_terminal.follow.start import follow, unfollow

__all__ = ["follow", "followed", "unfollow", "update_follows"]
