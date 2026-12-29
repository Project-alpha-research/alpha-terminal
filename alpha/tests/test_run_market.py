"""A run carries the name of the market whose bars it was tested on.

Seams: the engine's three calls, then the ledger, the headline of the stored run and the record of
tested runs. AMBER and RIVER are made up; the bars are always those of the name in the call.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from alpha_terminal.engine import tested_runs
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.runner import AlphaEngine

S1 = 'trades = [{"entry_i": 2, "exit_i": 5}]'
S2 = 'trades = [{"entry_i": 1, "exit_i": 7}]'
WALK = 'trades = [{"entry_i": 0, "exit_i": int(params["k"])}]'
RIVER = "# run: RIVER 1d\n"
AMBER = {"alpha_symbol": "AMBER", "alpha_timeframe": "1d"}
DIVIDENDS = "Prices leave dividends out"


def said(line: str, bars: str) -> str:
    return f"The script's first lines name {line}, but this test ran on {bars}."


@pytest.mark.parametrize(
    ("symbol", "frame", "line", "tested", "named"),
    [
        ("AMBER", "1d", "RIVER 1d", "AMBER 1d", "RIVER 1d"),
        ("AMBER", "1d", "RIVER 1h", "AMBER 1d", "RIVER 1h"),
        ("AMBER", "1d", "AMBER 1h", "AMBER 1d", "AMBER 1h"),
        ("AMBER", "1d", "RIVER", "AMBER 1d", "RIVER"),
        ("AMBER", "", "RIVER 1h", "AMBER 1h", "RIVER 1h"),
        ("", "", "RIVER 1d", "RIVER 1d", None),
        ("", "1d", "RIVER", "RIVER 1d", None),
        ("AMBER", "1d", "amber 1D", "AMBER 1d", None),
        ("AMBER", "1d", "AMBER", "AMBER 1d", None),
        ("AMBER", "1d", "AMBER_LONG 1d", "AMBER 1d", None),
        ("AMBER", "1d", "", "AMBER 1d", None),
    ],
)
def test_the_call_names_the_market_and_the_line_fills_what_it_leaves_open(
    f10, state: Path, symbol: str, frame: str, line: str, tested: str, named: str | None
) -> None:
    script = f"# run: {line}\n{S1}" if line else S1
    stats = AlphaEngine().run(script, f10(), symbol, frame).stats
    assert read_rows()[0]["market"] == tested.replace(" ", "|")
    assert load_run(1).headline().startswith(f"Run 1: {tested}, ")
    record = json.loads(tested_runs.tested_runs_path().read_text())[0]
    assert f"{record['symbol']} {record['timeframe']}" == tested
    assert stats["alphaNotes"].count("The script's first lines name") == int(named is not None)
    if named:
        assert said(named, tested) in stats["alphaNotes"].split("; ")


def test_a_monte_carlo_and_a_walk_forward_take_the_market_of_their_options(
    f10, state: Path
) -> None:
    engine = AlphaEngine()
    drawn = engine.montecarlo(RIVER + S1, f10(), runs=20, seed=1, options=AMBER)
    walked = engine.walkforward(
        RIVER + WALK, f10(), {"k": "1,2"}, folds=1, train=0.6, options=AMBER
    )
    assert [row["market"] for row in read_rows()] == ["AMBER|1d", "AMBER|1d"]
    for answer in (drawn, walked):
        assert answer["alphaNotes"].count(said("RIVER 1d", "AMBER 1d")) == 1


def test_a_try_counts_for_the_market_of_its_bars(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(RIVER + S1, f10(), "AMBER", "1d")
    assert engine.run(S2, f10(), "AMBER", "1d").stats["alphaEarlierLooks"] == 1
    assert engine.run(S2, f10(), "RIVER", "1d").stats["alphaEarlierLooks"] == 0


def test_an_old_row_is_read_with_its_true_market_and_the_file_stays(state: Path) -> None:
    old = {"kind": "run", "market": "RIVER|1d"}
    append_row({**old, "symbol": "AMBER", "timeframe": "1d"})
    append_row({**old, "symbol": "", "timeframe": "1d"})
    append_row(old)
    append_row({"kind": "run", "market": "AMBER|1D", "symbol": "AMBER", "timeframe": "1d"})
    before = ledger_path().read_bytes()
    markets = ["AMBER|1d", "RIVER|1d", "RIVER|1d", "AMBER|1d"]
    assert [row["market"] for row in read_rows()] == markets
    assert ledger_path().read_bytes() == before


@pytest.mark.parametrize(
    ("symbol", "line", "count"), [("BTC/USD", "SPY 1d", 0), ("SPY", "BTC/USD 1d", 1)]
)
def test_the_sentence_on_dividends_is_about_the_market_of_the_bars(
    f10, state: Path, symbol: str, line: str, count: int
) -> None:
    stats = AlphaEngine().run(f"# run: {line}\n{S1}", f10(), symbol, "1d").stats
    assert stats["alphaNotes"].count(DIVIDENDS) == count
