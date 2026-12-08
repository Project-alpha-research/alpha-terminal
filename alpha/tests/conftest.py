"""Every test gets its own home and config folders, also when one test file runs by hand.

The real LSE Terminal config folder holds the owner's data key. A test must never read or write it.
The check script already sets temporary folders for a full run; this fixture covers
`pytest alpha/tests/<file>` run directly.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    return home
