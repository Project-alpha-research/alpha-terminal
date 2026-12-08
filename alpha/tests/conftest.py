"""Every test gets its own home and config folders, also when one test file runs by hand.

The real LSE Terminal config folder holds the owner's data key, and our state folder holds the run
ledger. A test must never read or write either.
The check script already sets temporary folders for a full run; this fixture covers
`pytest alpha/tests/<file>` run directly.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    # A plain delenv of an unset name records nothing, so a value a test sets later would leak into
    # the next test. Setting it first makes monkeypatch restore the name to "absent".
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", "")
    monkeypatch.delenv("ALPHA_TERMINAL_STATE_DIR")
    return home


@pytest.fixture
def f10() -> Callable[..., pd.DataFrame]:
    """Builds 10 daily bars from 2020-01-01: open 100+i, low/high 2 either side, close open+1.

    `f10(bar3={"open": 120.0})` changes single cells. It is a fixture because a test file may not
    import another test file (that would need a second folder on pytest's path).
    """

    def build(**bar_changes: dict) -> pd.DataFrame:
        open_ = [100.0 + i for i in range(10)]
        frame = pd.DataFrame(
            {
                "ts": [1577836800 + i * 86400 for i in range(10)],
                "open": open_,
                "high": [o + 2 for o in open_],
                "low": [o - 2 for o in open_],
                "close": [o + 1 for o in open_],
                "volume": [1000.0] * 10,
            }
        )
        for bar, changes in bar_changes.items():
            for column, value in changes.items():
                frame.loc[int(bar.removeprefix("bar")), column] = value
        return frame

    return build
