"""Setup Lab: what happened after a setup on one market, beside random dates on the same market."""

from __future__ import annotations

from alpha_terminal.setup_lab.load import SetupLabError, load_bars
from alpha_terminal.setup_lab.study import SetupLabResult, setup_lab

__all__ = ["SetupLabError", "SetupLabResult", "load_bars", "setup_lab"]
