"""The lines RUN prints under its report, read as the page reads them: through the real engine.

The texts are literals from the order, never built by the code under test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.run_lines import run_lines
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.page import idea_document
from fastapi.testclient import TestClient

FUTURE = """up = df.close.shift(-1) > df.open.shift(-1)
trades = [{"entry_i": i + 1, "exit_i": i + 1} for i in range(len(df) - 1) if up.iloc[i]]
"""
# Not 8: the last trade is cut twice, and in the quiet copy no later entry shows that it went on.
WARNING = (
    "This rule may use future prices: 6 of 8 checks changed when later bars were changed. "
    "A stop or limit order inside the bar can also cause this. "
    "Do not trust these figures before the script is checked."
)
NOT_CHECKED = "Not checked for future prices."
DEFAULT_COSTS = "Costs: 0.10% a side, the default."
RECORDED = "Recorded as run 1. Ask the assistant what its figures mean."


def lines_of(script: str, bars: pd.DataFrame, **options: object) -> list[dict]:
    shown = AlphaEngine().run(script, bars, "T", "1d", dict(options)).to_json()
    return shown["alpha"]["alphaRunLines"]


def test_a_rule_that_reads_the_next_bar_gets_the_warning_on_the_page(state: Path, walk400) -> None:
    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
            return walk400

    app = build_app()
    app.state.registry.register(Bars())
    answer = TestClient(app, base_url="http://127.0.0.1").post(
        "/api/backtest",
        json={
            "engine": "python",
            "provider": "lse",
            "symbol": "TEST",
            "timeframe": "1d",
            "limit": 0,
            "options": {"extended_stats": True},
            "script": FUTURE,
        },
    )
    assert answer.status_code == 200, answer.text
    assert answer.json()["alpha"]["alphaRunLines"] == [
        {"text": WARNING, "warn": True},
        {"text": DEFAULT_COSTS, "warn": False},
        {"text": RECORDED, "warn": False},
    ]


def test_a_clean_rule_gets_its_costs_and_its_run_only(
    state: Path, walk400, lookahead_scripts
) -> None:
    assert lines_of(lookahead_scripts["CLEAN"], walk400) == [
        {"text": DEFAULT_COSTS, "warn": False},
        {"text": RECORDED, "warn": False},
    ]


def test_a_run_that_was_not_checked_says_so(state: Path, walk400) -> None:
    assert lines_of("trades = []", walk400)[0] == {"text": NOT_CHECKED, "warn": False}
    assert run_lines({"alphaCostsOn": 0, "alphaRunId": 3})[0]["text"] == NOT_CHECKED


@pytest.mark.parametrize(
    ("sent", "said"),
    [
        (0, "Costs are off: not after costs."),
        (0.005, "Costs: 0.005% a side, as sent."),
        (0.1, "Costs: 0.1% a side, as sent."),
    ],
)
def test_costs_the_caller_sent_are_named_as_sent(state: Path, walk400, sent, said) -> None:
    lines = lines_of("trades = []", walk400, commission_pct=sent)
    assert {"text": said, "warn": False} in lines


def test_a_run_that_could_not_be_recorded_says_so_in_red(state: Path, walk400) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    assert lines_of("trades = []", walk400)[-1] == {"text": "Not recorded.", "warn": True}


def test_the_ledger_row_and_the_report_page_do_not_hold_the_lines(state: Path, walk400) -> None:
    result = AlphaEngine().run(FUTURE, walk400, "T", "1d")
    rows = read_rows()
    assert "alphaRunLines" not in result.stats
    assert "alphaRunLines" not in json.dumps(rows)
    page = json.dumps(idea_document("script-abcdef01", rows))
    assert "All readings of run 1" in page
    assert "alphaRunLines" not in page and "Do not trust these figures" not in page
