"""A script stored before a module moved still runs, and its text and its hash stay as they were.

The scripts here are written with the old names on purpose: the ledger, the saved ideas and the
follows of the owner hold such texts, and they are run again word for word.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run, raw_trades, rerun
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.contract import BacktestError

pytestmark = pytest.mark.usefixtures("state")

OLD_LINE = "from alpha_terminal.research.us_calendar import next_session"
NEW_LINE = "from alpha_terminal.markets.us_calendar import next_session"
MONDAY = """from alpha_terminal.ideas.steps import in_out
{line}
trades = in_out(next_session(df).day_of_week == 0)
"""
OLD, NEW = MONDAY.format(line=OLD_LINE), MONDAY.format(line=NEW_LINE)


def backtest(script: str, frame: pd.DataFrame, **params: object):
    return AlphaEngine().run(script, frame, "TEST", "1d", {"params": params})


def test_a_stored_script_with_the_old_calendar_makes_the_same_trades(walk400) -> None:
    old, new = backtest(OLD, walk400), backtest(NEW, walk400)
    assert len(old.trades) > 50
    assert old.trades == new.trades and old.equity_curve == new.equity_curve
    row, rec = read_rows()[0], load_run(1)
    assert rec.script == OLD
    assert row["script_sha256"] == sha256(OLD.encode()).hexdigest()
    assert rerun(rec).trades == new.trades
    assert len(raw_trades(rec)[0]) == len(new.trades)


@pytest.mark.parametrize(
    ("lines", "name", "now"),
    [
        ("from alpha_terminal.home.bars import Pacer as x", "x", "markets.bars:Pacer"),
        ("from alpha_terminal.home import bars", "bars", "markets.bars:"),
        ("from alpha_terminal.home import trend, universe as x", "x", "markets.universe:"),
        ("from alpha_terminal.home import trend, universe as x", "trend", "home.trend:"),
        ("import alpha_terminal.home.tables as x", "x", "markets.tables:"),
        ("import alpha_terminal.home.tables\nx = alpha_terminal.home.tables", "x",
         "markets.tables:"),
        ("from alpha_terminal.research import us_calendar", "us_calendar", "markets.us_calendar:"),
        ("from alpha_terminal.sizing.fees import order_fee", "order_fee", "engine.fees:order_fee"),
        ("def f():\n    from alpha_terminal.sizing import fees\n    return fees\nx = f()", "x",
         "engine.fees:"),
    ],
)  # fmt: skip
def test_each_moved_module_is_found_however_it_was_imported(
    walk400, lines: str, name: str, now: str
) -> None:
    module, _, inside = now.partition(":")
    same = f"import importlib\nm = importlib.import_module('alpha_terminal.{module}')\n"
    wanted = f"m.{inside}" if inside else "m"
    check = f"{same}assert {name} is {wanted}\ntrades = [{{'entry_i': 1, 'exit_i': 2}}]"
    assert len(backtest(f"{lines}\n{check}", walk400).trades) == 1


@pytest.mark.parametrize(
    ("last", "said"),
    [
        ("trades = [1 / 0]", "ZeroDivisionError: division by zero (line 4)"),
        ("trades = [", "syntax error at line 4"),
        ("return 1", "syntax error at line 4"),
        ("import alpha_terminal.home.gone", "No module named 'alpha_terminal.home.gone' (line 4)"),
    ],
)
def test_an_error_names_the_line_of_the_stored_text(walk400, last: str, said: str) -> None:
    with pytest.raises(BacktestError) as caught:
        backtest(f"{OLD}{last}", walk400)
    assert said in str(caught.value)


def test_a_script_that_writes_an_old_name_in_a_text_keeps_the_text(walk400) -> None:
    text = "alpha_terminal.home.bars"
    script = f"assert len({text!r}) == {len(text)}\n{OLD}"
    assert np.isfinite(backtest(script, walk400).net_profit)
