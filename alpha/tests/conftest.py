"""Every test gets its own home and config folders, also when one test file runs by hand.

The real LSE Terminal config folder holds the owner's data key, and our state folder holds the run
ledger. A test must never read or write either.
The check script already sets temporary folders for a full run; this fixture covers
`pytest alpha/tests/<file>` run directly.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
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
    # `main()` sets this name for the whole process; without a restore it would start background
    # writes of the runs table in every test after it.
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "")
    monkeypatch.delenv("ALPHA_TERMINAL_URL")
    return home


@pytest.fixture(autouse=True)
def clean_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test asks the terminal for a market's class, and the clock of the bar cleaning is fixed.

    A test that needs a class sets its own `lookup`; this guards against any network call.
    """
    from alpha_terminal.engine import clean

    monkeypatch.setattr(clean, "lookup", lambda symbol: None)
    monkeypatch.setattr(clean, "clock", lambda: datetime(2026, 12, 9, 12, tzinfo=UTC))


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Their app downloads the news itself, so a scan in a test would ask a real server for it."""

    def refuse(*_args, **_kwargs):
        raise urllib.error.URLError("no downloads in a test")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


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


@pytest.fixture
def walk400() -> pd.DataFrame:
    """400 seeded daily bars from 2010-01-01: a random walk with a small gap at each open."""
    rng = np.random.default_rng(7)
    n = 400
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * 1.003
    low = np.minimum(o, c) * 0.997
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(n) * 86400,
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "volume": 1e3,
        }
    )


_CLEAN = """fast = df.close.rolling(5).mean(); slow = df.close.rolling(20).mean()
trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""
_SHIFT = """up = (df.close.shift(-1) > df.close).to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(1, len(df) - 2) if up[i]]"""
_SAME_BAR = (
    'trades = [{"entry_i": i, "exit_i": i + 1} '
    "for i in range(1, len(df) - 1) if df.close[i] > df.open[i]]"
)
_CENTRED = """m = df.close.rolling(5, center=True).mean().to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2}
          for i in range(3, len(df) - 2) if df.close[i] < m[i]]"""
_FULL_MEDIAN = """mid = df.close.median()
trades = []; e = None
for i in range(1, len(df) - 1):
    if e is None and df.close[i] < mid: e = i + 1
    elif e is not None and df.close[i] > mid:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""


@pytest.fixture
def lookahead_scripts() -> dict[str, str]:
    """The scripts of the look-ahead order: one clean, four that read the future.

    A fixture for the same reason as `f10`: a test file may not import another test file.
    """
    return {
        "CLEAN": _CLEAN,
        "SHIFT": _SHIFT,
        "SAME_BAR": _SAME_BAR,
        "CENTRED": _CENTRED,
        "FULL_MEDIAN": _FULL_MEDIAN,
    }
