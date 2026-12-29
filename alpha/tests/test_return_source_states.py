"""Part 2 of `where_from(run)`: calm and wild are named only when the market has two states.

Each market is planted, and the strategy holds it all the time. The figures were worked out before
the change, with the BIC of statsmodels for one state and for two.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import return_source
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.stress import where_from

DAY = 86400
NOT_TOLD = (
    "The state of the day before did not tell calm days from wild days here, "
    "so do not use this split."
)
HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'


def new_mean() -> np.ndarray:
    r = np.random.default_rng(500)
    return np.r_[r.normal(-0.002, 0.007, 700), r.normal(0.0025, 0.007, 1300)]


def noise() -> np.ndarray:
    return np.random.default_rng(500).normal(0, 0.01, 2000)


def blocks() -> np.ndarray:
    r = np.random.default_rng(500)
    return np.concatenate([r.normal(0, v, 250) for v in (0.005, 0.03) * 4])


def day_by_day() -> np.ndarray:
    return np.random.default_rng(500).normal(0, np.tile([0.005, 0.025], 500))


def bars_of(moves: np.ndarray, step: int = DAY) -> pd.DataFrame:
    close = 100 * np.cumprod(1 + np.r_[0.0, moves])
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    ts = 1262304000 + np.arange(len(close)) * step
    return pd.DataFrame(
        {"ts": ts, "open": opened, "high": high, "low": low, "close": close, "volume": 1e3}
    )


def states_of(moves: np.ndarray, step: int = DAY) -> list[str]:
    bars = bars_of(moves, step)
    held = {"ts": bars["ts"].tolist()[1:], "returns": moves.tolist(), "bars_per_year": 365.25}
    return return_source.work_out(held, bars)["states"]


def rows_of(table: str) -> list[list[str]]:
    """The cells of the calm and of the wild row: state, bars, daily move and the rest."""
    head, *rows = table.split("\n")
    assert head.split("  ")[0].strip() == "Market" and "Market's daily move" in head
    return [row.split() for row in rows]


@pytest.mark.parametrize(("moves", "daily"), [(new_mean(), "0.7%"), (noise(), "1.0%")])
def test_a_market_with_one_volatility_has_no_calm_and_wild_table(
    moves: np.ndarray, daily: str
) -> None:
    assert states_of(moves) == [
        f"No calm and wild markets were found: this market moved about {daily} a day all the time."
    ]


def test_two_planted_states_show_how_much_the_market_moved_in_each() -> None:
    table, *more = states_of(blocks())
    calm, wild = rows_of(table)
    assert int(calm[1]) == pytest.approx(998, abs=5)
    assert int(wild[1].replace(",", "")) == pytest.approx(1001, abs=5)
    assert (calm[2], wild[2]) == ("0.6%", "3.0%")
    assert NOT_TOLD not in more
    assert "always finds two states" not in " ".join(more)


def test_a_state_that_tells_nothing_about_the_next_day_says_so() -> None:
    table, *more = states_of(day_by_day())
    calm, wild = rows_of(table)
    assert (calm[2], wild[2]) == ("2.5%", "0.5%")
    assert NOT_TOLD in more


def test_bars_that_are_not_days_are_not_called_days() -> None:
    (one,) = states_of(noise(), 3600)
    assert one.endswith("this market moved about 1.0% a bar all the time.")
    table, *more = states_of(day_by_day(), 3600)
    assert "Market's move a bar" in table and "daily" not in table
    assert NOT_TOLD.replace("day", "bar") in more


def test_a_state_without_days_has_no_move(monkeypatch: pytest.MonkeyPatch) -> None:
    from alpha_validation import regimes

    found = {"converged": True, "one_state": False, "causal_state": [-1] + [0] * 1999}
    monkeypatch.setattr(regimes, "volatility_regimes", lambda market, k: found)
    table, *more = states_of(noise())
    assert table.split("\n")[2].split("  ")[0] == "wild" and NOT_DEFINED in table.split("\n")[2]
    assert NOT_TOLD in more


def test_only_the_variance_makes_a_state() -> None:
    from alpha_validation.regimes import volatility_regimes

    two, one = volatility_regimes(blocks()), volatility_regimes(new_mean())
    assert (two["one_state"], one["one_state"]) == (False, True)
    assert two["means"][0] == two["means"][1] == pytest.approx(0, abs=0.001)
    assert np.sqrt(two["variances"]) == pytest.approx([0.005, 0.03], rel=0.1)


@pytest.mark.parametrize("moves", [new_mean(), day_by_day()])
def test_the_page_and_the_printed_text_give_the_same_lines(
    moves: np.ndarray, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(return_source, "lookup", lambda symbol: None)
    AlphaEngine().run(HOLD, bars_of(moves), "TEST", "1d", {})
    text = str(where_from(1))
    on_page = dict(return_source.page_parts(read_rows()[0]))["2. Calm and wild markets"]
    assert "\n".join(on_page) in text
    assert on_page[0].startswith("No calm and wild") or NOT_TOLD in on_page
