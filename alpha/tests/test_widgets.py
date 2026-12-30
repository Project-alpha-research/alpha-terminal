"""Runs the Node widget tests (`alpha/tests/widgets/test_*.mjs`) inside the check.

Why: a Home widget is JavaScript that only their dashboard runs, so Node runs it against their own
bridge. A missing Node fails the check and never skips it: a skipped widget test would let a broken
board pass.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from alpha_terminal.home import board as board_module
from alpha_terminal.home.board import build_board
from alpha_terminal.markets.tables import column_name, market_name

COLUMN_SYMBOLS = ["AAPL", "BTC/USD", "BRK.B", " spy ", "///", "EUR/USD"]
MARKET_NAMES = [
    "btc_usd",
    "eth_usdt",
    "brk_b",
    "spy",
    "a_b_usd",
    "spy_gld",
    "usd",
    "eur_usd",
    "m_1",
]
ROOT = Path(__file__).resolve().parents[2]
WIDGET_TESTS = Path(__file__).resolve().parent / "widgets"


def node_path() -> str:
    found = shutil.which("node")
    if found is None:
        pytest.fail("Node 18 or newer is needed for the widget tests.")
    return found


def test_node_missing_fails_and_never_skips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(
        pytest.fail.Exception, match="Node 18 or newer is needed for the widget tests."
    ):
        node_path()


def test_widget_suite(tmp_path: Path) -> None:
    board_file = tmp_path / "board.json"
    board_file.write_text(json.dumps(build_board()), encoding="utf-8")
    limits = {
        "DASH_CODE_MAX": board_module.DASH_CODE_MAX,
        "DASH_EVERY": list(board_module.DASH_EVERY),
    }
    (tmp_path / "limits.json").write_text(json.dumps(limits), encoding="utf-8")
    columns = {symbol: column_name(symbol) for symbol in COLUMN_SYMBOLS}
    (tmp_path / "columns.json").write_text(json.dumps(columns), encoding="utf-8")
    markets = {name: market_name(name) for name in MARKET_NAMES}
    (tmp_path / "markets.json").write_text(json.dumps(markets), encoding="utf-8")
    # A directory is not enough: Node's default pattern does not match `test_*.mjs`.
    files = sorted(str(path) for path in WIDGET_TESTS.glob("test_*.mjs"))
    assert files, "no widget test files were found"
    done = subprocess.run(
        [node_path(), "--test", *files],
        cwd=ROOT,
        env={
            **os.environ,
            "ALPHA_BOARD_JSON": str(board_file),
            "ALPHA_COLUMN_CASES": str(tmp_path / "columns.json"),
            "ALPHA_MARKET_CASES": str(tmp_path / "markets.json"),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    tail = "\n".join((done.stdout + done.stderr).splitlines()[-60:])
    assert done.returncode == 0, tail
