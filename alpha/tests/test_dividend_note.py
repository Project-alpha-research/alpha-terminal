"""A stock result says once that its prices leave dividends out, and no figure moves with it.

Seams: `clean.dividend_note`, the engine's three calls, `setup_lab` and `trade_setup`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.clean import dividend_note
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.setup_lab import setup_lab, trade_setup

SENTENCE = "Prices leave dividends out, for a strategy and for holding alike."
FILE = "My Data file '{}', a local file and not LSE market data"
ONE_TRADE = 'trades = [{"entry_i": 2, "exit_i": 5}]'
WALK = 'trades = [{"entry_i": 0, "exit_i": int(params["k"])}]'


def notes(stats: dict) -> list[str]:
    return stats["alphaNotes"].split("; ")


def run(bars: pd.DataFrame, symbol: str, frame: str = "1d", script: str = ONE_TRADE, **options):
    return AlphaEngine().run(script, bars, symbol, frame, options).stats


@pytest.mark.parametrize(
    ("symbol", "source", "said"),
    [
        ("SPY", "", True),
        ("SPY", "LSE market data (My Data has no dataset named 'SPY')", True),
        ("AAA_LONG", FILE.format("AAA_LONG"), True),
        ("SPY", FILE.format("SPY"), False),
        ("BTC/USD", "", False),
        ("GOLD.F", "", False),
        ("gold.f", "", False),
        ("", "", False),
    ],
)
def test_which_names_get_the_sentence(f10, symbol: str, source: str, said: bool) -> None:
    want = SENTENCE if said else ""
    assert dividend_note(symbol, f10(), source) == want
    stats = run(f10(), symbol, alpha_data_source=source)
    assert notes(stats).count(SENTENCE) == int(said)


def test_bars_with_their_own_dividends_get_no_sentence(f10) -> None:
    bars = f10().assign(dividend=0.0)
    assert dividend_note("SPY", bars) == ""
    assert SENTENCE not in notes(run(bars, "SPY"))


def test_hourly_bars_get_it_once(f10) -> None:
    bars = f10()
    bars["ts"] = [1577977200 + 3600 * i for i in range(10)]
    assert notes(run(bars, "SPY", "1h")).count(SENTENCE) == 1


def test_the_scripts_pin_names_the_market_only_when_the_call_does_not(f10) -> None:
    assert notes(run(f10(), "", script="# run: SPY 1d\n" + ONE_TRADE)).count(SENTENCE) == 1
    pinned = "# run: BTC/USD 1d\n" + ONE_TRADE
    assert notes(run(f10(), "SPY", script=pinned)).count(SENTENCE) == 1


def test_monte_carlo_and_walk_forward_get_it_once(walk400) -> None:
    market = {"alpha_symbol": "SPY", "alpha_timeframe": "1d"}
    drawn = AlphaEngine().montecarlo(ONE_TRADE, walk400, runs=20, seed=1, options=market)
    walked = AlphaEngine().walkforward(WALK, walk400, {"k": "1,2"}, folds=2, options=market)
    assert notes(drawn).count(SENTENCE) == notes(walked).count(SENTENCE) == 1


def test_no_other_reading_moves(walk400, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same bars and name with and without the sentence, each on its own empty ledger."""
    found = []
    for folder, source in (("a", ""), ("b", FILE.format("SPY"))):
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / folder))
        found.append(run(walk400, "SPY", alpha_data_source=source))
    said, silent = found
    data_note = f"Data: {silent.pop('alphaDataSource')}."
    assert SENTENCE in notes(said)
    assert [n for n in notes(said) if n != SENTENCE] == [n for n in notes(silent) if n != data_note]
    assert {**said, "alphaNotes": ""} == {**silent, "alphaNotes": ""}


@pytest.mark.parametrize(("symbol", "said"), [("SPY", 1), ("BTC/USD", 0), ("GOLD.F", 0)])
def test_setup_lab_ends_its_notes_with_it(f10, symbol: str, said: int) -> None:
    result = setup_lab(f10(), lambda df: df.index == 2, symbol=symbol, horizons=(1,))
    assert result.data["notes"].count(SENTENCE) == result.text.count(SENTENCE) == said
    if said:
        assert result.data["notes"][-1] == SENTENCE
    own = setup_lab(f10().assign(dividend=0.0), lambda df: df.index == 2, symbol=symbol)
    assert SENTENCE not in own.text


@pytest.mark.parametrize(("symbol", "said"), [("SPY", 1), ("BTC/USD", 0)])
def test_a_setup_trade_ends_its_notes_with_it(walk400, symbol: str, said: int) -> None:
    result = trade_setup(walk400, lambda df: df.index == 20, symbol=symbol)
    assert result.data["notes"].count(SENTENCE) == result.text.count(SENTENCE) == said
    if said:
        assert result.data["notes"][-1] == SENTENCE
