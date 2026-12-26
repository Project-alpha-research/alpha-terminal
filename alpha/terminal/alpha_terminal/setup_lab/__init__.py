"""Setup Lab: what happened after a setup on one market, beside random dates on the same market.

`scan_setup` asks the bars library which markets show the setup now,
and `setup_many` pools what happened after it on all of them, each class of market apart.
"""

from __future__ import annotations

from alpha_terminal.setup_lab.load import SetupLabError, load_bars
from alpha_terminal.setup_lab.many import setup_many
from alpha_terminal.setup_lab.scan import scan_setup
from alpha_terminal.setup_lab.study import SetupLabResult, setup_lab

__all__ = ["SetupLabError", "SetupLabResult", "load_bars", "scan_setup", "setup_lab", "setup_many"]
