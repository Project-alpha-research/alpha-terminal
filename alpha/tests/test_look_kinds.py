"""Every kind of look says how a repeat of it is known after new bars; a new kind must choose.

Seams: the code that writes the looks, and the ledger rows of looks at a run.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import alpha_terminal
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import record_look
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.stress import stress

pytestmark = pytest.mark.usefixtures("state")

# New bars do not hide the first run: the matches, the settings or the bars asked for tell it.
KNOWN = {
    "setup_lab", "setup_trade", "when_it_works", "setup_compare", "event_days", "candle_table",
    "portfolio_test", "pair_trade", "rank_markets", "market_study", "mine_shapes", "find_shape",
    "night_day", "report_month", "grow", "published", "bot_test", "look", "stress",
    "market_search",
}  # fmt: skip
# The rule comes as a function or lies in other runs, so the settings do not say which one it was.
# The first six are known by their marks. A mix, a sheet of the eye test and a hunt are not.
RULE = {
    "take_apart", "setup_many", "panel", "rank_account", "adds_anything", "trade_filter",
    "mix", "eye_test", "hunt", "hunt_look",
}  # fmt: skip
ABOUT_TODAY = {"setup_scan", "unusual", "lookalike", "forecast"}
# The calls that write a look, and the place of the kind among what they are given.
WRITERS = {"record": 0, "error_row": 0, "append": 1}


def kinds_written() -> set[str]:
    """Each kind of look in the code: given to a writer, or beside the look key of a row."""
    home, kinds = Path(alpha_terminal.__file__).parent, set()
    for path in home.rglob("*.py"):
        code = path.read_text(encoding="utf-8")
        if "look_key" not in code and "record(" not in code and "append(" not in code:
            continue
        given: list[ast.expr] = []
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in WRITERS:
                given += node.args[WRITERS[node.func.id] :][:1]
            elif isinstance(node, ast.Dict):
                held = {getattr(key, "value", ""): value for key, value in _pairs(node)}
                given += [held["kind"]] if {"kind", "look_key"} <= set(held) else []
        for value in given:
            if isinstance(value, ast.Constant):
                kinds.add(value.value)
            elif isinstance(value, ast.Name) and value.id.isupper():
                name = ".".join(path.relative_to(home.parent).with_suffix("").parts)
                kinds.add(getattr(importlib.import_module(name), value.id))
    return kinds


def _pairs(node: ast.Dict) -> zip:
    return zip(node.keys, node.values, strict=True)


def test_every_kind_of_look_is_in_one_of_the_three_lists() -> None:
    lists = [KNOWN, RULE, ABOUT_TODAY]
    assert sum(map(len, lists)) == len(set.union(*lists))
    assert kinds_written() == set.union(*lists)


SCRIPT = """trades = [{"entry_i": i, "exit_i": i + 4} for i in range(60, len(df) - 9, 20)]"""


def test_a_look_at_a_run_names_the_look_at_the_same_test_on_older_bars(
    walk400: pd.DataFrame,
) -> None:
    said = "The same test was made before on older bars: run "

    def looks(bars: pd.DataFrame, script: str = SCRIPT) -> list[str]:
        run = AlphaEngine().run(script, bars, "TEST", "1d", {}).stats["alphaRunId"]
        row = read_rows()[run - 1]
        return [record_look(row, "one", {}), record_look(row, "two", {}), stress(run)]

    assert not any("made before" in text for text in looks(walk400.iloc[:-1]))
    again = looks(walk400)
    assert [f"{said}{run} on" in text for run, text in zip((2, 3, 4), again, strict=True)] == [
        True
    ] * 3
    assert not any(said in text for text in looks(walk400, SCRIPT.replace("+ 4", "+ 5")))
