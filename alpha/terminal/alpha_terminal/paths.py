"""Where our own small files live.

One rule in one place: `ALPHA_TERMINAL_STATE_DIR` when it is set and not empty, else a folder named
`alpha` inside their config folder. It only builds a path and creates nothing, so asking for it is
safe anywhere, also in a test that must not touch a real folder.
"""

from __future__ import annotations

import os
from pathlib import Path

from lse_terminal.engine import config


def state_dir() -> Path:
    override = os.environ.get("ALPHA_TERMINAL_STATE_DIR")
    return Path(override) if override else config.config_dir() / "alpha"
