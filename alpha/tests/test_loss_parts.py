"""Planted losses through the real engine: each names its own cause first."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.loss_parts import (
    Stretch,
    deepest_fall,
    first_cause,
    how_common,
    shares,
    trades_inside,
)
from alpha_terminal.engine.recorded import Recorded, load_run
from alpha_terminal.engine.run_series import equity_by_bar, returns_by_bar
from alpha_terminal.engine.runner import AlphaEngine

DAY = 86400
START = 1577836800
EVERY_10 = 'trades = [{"entry_i": i, "exit_i": i + 8} for i in range(1, len(df) - 9, 10)]'


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def bars(moves: np.ndarray) -> pd.DataFrame:
    """Bars that open at the close before, so a trade at the open earns the closes' moves."""
    close = 100 * np.cumprod(1 + moves)
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": START + np.arange(len(moves)) * DAY,
            "open": opened,
            "high": np.maximum(opened, close) * 1.001,
            "low": np.minimum(opened, close) * 0.999,
            "close": close,
            "volume": 1e3,
        }
    )


def run(moves: np.ndarray, script: str = EVERY_10, **options) -> Recorded:
    AlphaEngine().run(script, bars(moves), "T", "1d", options)
    return load_run(1)


def parts(found: Recorded, stretch: Stretch | None = None, **days) -> dict[str, float]:
    where = stretch or deepest_fall(equity_by_bar(found))
    assert where is not None
    return shares(found, where, **days)


@pytest.fixture
def quiet() -> np.ndarray:
    """600 bars that drift up a little."""
    return np.random.default_rng(2).normal(0.0006, 0.004, 600)


def test_a_market_fall_is_named(quiet: np.ndarray) -> None:
    quiet[300:360] = np.random.default_rng(3).normal(-0.006, 0.004, 60)
    found = parts(run(quiet))
    assert first_cause(found) == "market"
    assert found["market"] > 0.8


def test_one_bad_trade_is_named(quiet: np.ndarray) -> None:
    # The market falls 20% while the trade of bar 301 is open, then regains it while out.
    quiet[290:330] = 0.0
    quiet[302], quiet[309] = -0.20, 0.25
    recorded = run(quiet)
    found = parts(recorded, Stretch(START + 290 * DAY, START + 329 * DAY))
    assert first_cause(found) == "trades"
    assert found["market"] < 0.2
    # A stretch that ends while the trade is still open counts what it had lost by then.
    found = parts(recorded, Stretch(START + 290 * DAY, START + 305 * DAY))
    assert first_cause(found) == "trades"


def test_the_trades_and_their_costs_add_up_to_the_loss(quiet: np.ndarray) -> None:
    # Overlapping, short and same-bar trades with sizes of their own, one of them on the first bar.
    script = (
        'trades = [{"entry_i": i, "exit_i": i + i % 9, "qty": 100 + i,'
        ' "dir": "short" if i % 2 else "long"} for i in range(0, len(df) - 9, 5)]'
    )
    recorded = run(quiet, script)
    stretch = Stretch(START + 203 * DAY, START + 417 * DAY)
    own = returns_by_bar(recorded)
    inside = own[stretch.holds(own.index.to_numpy())].sum()
    found = trades_inside(recorded, stretch)
    assert sum(p.moved - p.paid for p in found) == pytest.approx(inside, abs=1e-12)
    assert sum(p.moved - p.paid for p in trades_inside(recorded)) == pytest.approx(own.sum())


def test_noise_has_no_first_cause() -> None:
    # Long or short by a coin on a market without drift: nothing planted, so nothing is named.
    moves = np.random.default_rng(100).normal(0, 0.01, 1000)
    script = (
        "import numpy as np\nside = np.random.default_rng(0).integers(0, 2, 200)\n"
        'trades = [{"entry_i": i, "exit_i": i + 8, "dir": ["long", "short"][side[i // 10]]}'
        " for i in range(1, len(df) - 9, 10)]"
    )
    assert first_cause(parts(run(moves, script))) is None


def test_a_data_jump_is_named_and_taken_out_of_the_rest(quiet: np.ndarray) -> None:
    quiet[302] = -0.55
    faulty = {START + 302 * DAY}
    found = parts(run(quiet), fault_days=faulty)
    assert first_cause(found) == "data"
    assert found["market"] < 0.2
    assert found["trades"] < 0.2


def test_costs_are_named_when_nothing_moves() -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 1} for i in range(1, len(df) - 2, 2)]'
    found = parts(run(np.zeros(200), script))
    assert first_cause(found) == "costs"
    assert found["costs"] == pytest.approx(1.0, abs=0.01)


def test_a_small_position_is_measured_against_the_account(quiet: np.ndarray) -> None:
    quiet[300:360] = np.random.default_rng(3).normal(-0.006, 0.004, 60)
    stretch = Stretch(START + 299 * DAY, START + 359 * DAY)
    whole = parts(run(quiet), stretch)
    script = EVERY_10.replace('"exit_i": i + 8', '"exit_i": i + 8, "qty": 100')
    AlphaEngine().run(script, bars(quiet), "T", "1d", {})
    small = shares(load_run(2), stretch)
    assert small["trades"] == pytest.approx(whole["trades"], abs=0.05)
    assert small["costs"] == pytest.approx(whole["costs"], abs=0.02)
    # A tenth of the account in the market loses a tenth of its fall, not all of it.
    assert small["market"] == pytest.approx(whole["market"], abs=0.1)


def test_losses_on_release_days_are_named(quiet: np.ndarray) -> None:
    days = [303, 313, 323, 333, 343]
    quiet[295:350] = np.random.default_rng(4).normal(0.0, 0.001, 55)
    quiet[days] = -0.03
    # The market regains each fall while the run is out, so holding it lost little.
    quiet[[309, 319, 329, 339, 349]] = 0.03
    releases = {START + d * DAY for d in days}
    stretch = Stretch(START + 299 * DAY, START + 348 * DAY)
    found = parts(run(quiet), stretch, release_days=releases)
    assert max(found, key=found.__getitem__) == "releases"


def test_a_wild_market_is_named(quiet: np.ndarray) -> None:
    # Up and down moves ten times the usual size; the run is out for half of the falls.
    swing = np.where(np.arange(60) % 2, 0.040, -0.042)
    quiet[300:360] = swing
    found = parts(run(quiet), Stretch(START + 299 * DAY, START + 359 * DAY))
    assert max(found, key=found.__getitem__) == "volatility"
    assert found["volatility"] > 0.9


def test_two_close_shares_are_not_settled() -> None:
    none = dict.fromkeys(("costs", "volatility", "releases", "data"), 0.0)
    assert first_cause({"market": 0.80, "trades": 0.75, **none}) is None
    assert first_cause({"market": 0.45, "trades": 0.10, **none}) is None
    assert first_cause({"market": 0.80, "trades": 0.60, **none}) == "market"


def test_a_usual_fall_reads_as_common() -> None:
    usual = np.random.default_rng(8).normal(0.0004, 0.01, 1500)
    equity = np.cumprod(1 + usual)
    depth = float((1 - equity / np.maximum.accumulate(equity)).max())
    assert 0.1 < how_common(usual, depth, 1) < 0.9
    assert how_common(usual, 0.95, 1) == 0.0
    assert how_common(usual, 0.0, 1) == 1.0
    # A shorter history falls this deep less often.
    assert how_common(usual, depth, 1, length=100) < how_common(usual, depth, 1)
    assert how_common(usual, depth, 1, length=1500) == how_common(usual, depth, 1)


def test_a_stretch_that_gained_is_refused(quiet: np.ndarray) -> None:
    found = run(np.full(100, 0.002))
    with pytest.raises(ValueError, match="did not lose"):
        parts(found, Stretch(START, START + 99 * DAY))
