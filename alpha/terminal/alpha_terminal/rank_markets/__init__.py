"""Rank markets: a model scores every market of the bars library, read only on unseen years.

With `models`, several of them stand beside plain momentum on the same days.
"""

from __future__ import annotations

from alpha_terminal.rank_markets.study import rank_markets

__all__ = ["rank_markets"]
