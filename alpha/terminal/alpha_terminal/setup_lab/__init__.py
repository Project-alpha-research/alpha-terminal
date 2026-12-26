"""Setup Lab: what happened after a setup on one market, beside random dates on the same market.

`scan_setup` asks the bars library which markets show the setup now, and
`trade_setup` trades the setup with a stop, a target and a time limit.
"""

from __future__ import annotations

from alpha_terminal.setup_lab.load import SetupLabError, load_bars
from alpha_terminal.setup_lab.scan import scan_setup
from alpha_terminal.setup_lab.study import SetupLabResult, setup_lab
from alpha_terminal.setup_lab.trade import trade_setup

__all__ = [
    "SetupLabError",
    "SetupLabResult",
    "load_bars",
    "scan_setup",
    "setup_lab",
    "trade_setup",
]
