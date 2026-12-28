"""The edge hunt: many ideas, one reading for each, every try counted.

`hunt.start("stocks")` begins; the other calls say how it goes. Each gives back a text to quote.
"""

from alpha_terminal.hunt.ask import start, status, stop
from alpha_terminal.hunt.one_idea import idea, look

__all__ = ["idea", "look", "start", "status", "stop"]
