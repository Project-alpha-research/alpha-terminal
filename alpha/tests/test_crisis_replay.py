"""What a run did in known market falls, and one very bad day at its worst moment.

The shock is checked against accounts worked out by hand and against the slow way of putting the
day on every bar in turn. The replays use made-up daily bars with one planted fall.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.crises import HINDSIGHT, WINDOWS, replay, windows_of
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.shock import (
    BALANCED,
    LOOKS_BACK,
    NEVER_HELD,
    held_over_close,
    worst_with,
)
from alpha_terminal.how_bad import how_bad
from alpha_terminal.reports.words import FORBIDDEN_WORDS

DAY = 86400
HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
# Out over the fall of early 2020: leaves on 10 February and comes back on 10 April.
ASIDE = """import pandas as pd
day = pd.to_datetime(df["ts"], unit="s")
out, back = (int((day == d).to_numpy().argmax()) for d in ("2020-02-10", "2020-04-10"))
trades = [{"entry_i": 0, "exit_i": out}, {"entry_i": back, "exit_i": len(df) - 1}]"""


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def at(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp())


def frame(days: np.ndarray, close: np.ndarray) -> pd.DataFrame:
    open_ = np.r_[close[0], close[:-1]]
    high, low = np.maximum(open_, close), np.minimum(open_, close)
    columns = {"open": open_, "high": high, "low": low, "close": close, "volume": 1e3}
    return pd.DataFrame({"ts": days, **columns})


def market(first: str, last: str, fall: float = 0.3) -> pd.DataFrame:
    """A bar on every day, a wave of 1% around 100, and `fall` from 2020-02-19 to 2020-03-23."""
    days = np.arange(at(first), at(last) + 1, DAY)
    high, low = at("2020-02-19"), at("2020-03-23")
    line = np.interp(days, [high, low], [0.0, np.log(1 - fall)])
    wave = np.where((days >= high) & (days <= low), 0.0, 0.01 * np.sin(days / DAY / 5))
    return frame(days, 100 * np.exp(line + wave))


def backtest(
    bars: pd.DataFrame, script: str = HOLD, symbol: str = "TEST", frame_: str = "1d", **options
) -> int:
    AlphaEngine().run(script, bars, symbol, frame_, {"commission_pct": 0, **options})
    return len(read_rows())


def told(run: int, name: str) -> str:
    """The line of the window `name` in the text of the call."""
    return next(line for line in str(how_bad(run)).split("\n") if line.startswith(name))


# One very bad day at the worst moment.


def test_the_worst_moment_by_hand() -> None:
    equity = np.array([1.00, 1.20, 0.90, 1.00])
    found = worst_with(equity, np.array([0.0, 1, 1, 1]), 0.20, 1.0)
    assert found.fall == pytest.approx(0.40)
    assert found.without == pytest.approx(0.25)
    assert found.bar == 2  # the bar after the high
    # The same day after the last bar would leave 0.80, only a third below the high of 1.20.
    assert found.fall > 1 - 0.80 / 1.20
    early = worst_with(equity, np.array([0.0, 1, 0, 0]), 0.20, 1.0)
    assert (early.fall, early.bar) == (pytest.approx(0.28), 1)
    out = worst_with(equity, np.zeros(4), 0.20, 1.0)
    assert (out.fall, out.bar) == (pytest.approx(0.25), None)


def test_an_account_that_is_gone_cannot_fall_deeper() -> None:
    size = np.array([0.0, 1, 1, 1])
    for last in (0.0, -0.3):
        found = worst_with(np.array([1.0, 1.2, 0.9, last]), size, 0.2, 1.0)
        assert (found.fall, found.without, found.bar) == (1.0, 1.0, None)
    whole = worst_with(np.array([1.0, 1.0]), np.array([0.0, 1.0]), 1.0, 1.0)
    assert (whole.fall, whole.bar, whole.all_gone) == (1.0, 1, True)
    assert not worst_with(np.array([1.0, 1.0]), np.array([0.0, 1.0]), 0.99, 1.0).all_gone


def test_the_size_held_over_a_close_by_hand() -> None:
    def trade(entry: int, leave: int, side: str, qty: float) -> SimpleNamespace:
        return SimpleNamespace(
            _entry_i=entry, _exit_i=leave, direction=side, qty=qty, entry_price=1.0
        )

    trades = [trade(1, 3, "long", 5.0), trade(2, 4, "short", 2.0)]
    again = SimpleNamespace(trades=trades, equity=np.array([1000.0, 1000, 800, 1000, 1000]))
    closes = np.array([100.0, 110, 120, 130, 140])
    # Over close 1: 5 x 110. Over close 2: (5 - 2) x 120 of 800. Over close 3: 2 x 130 short.
    assert held_over_close(again, closes).tolist() == pytest.approx([0, 0, 0.55, 0.45, -0.26])


def test_the_markets_own_worst_day_is_the_one_that_is_put_in() -> None:
    run = backtest(market("2020-01-01", "2020-12-31"))
    shock = how_bad(run).data["shock"]
    own = shock["market"]["shock"]
    assert own != pytest.approx(0.20)
    named = how_bad(run, shock_pct=own * 100).data["shock"]["named"]
    assert shock["market"]["worst_fall"] == pytest.approx(named["worst_fall"])
    assert shock["market"]["worst_fall"] < shock["named"]["worst_fall"]


@pytest.mark.parametrize("seed", range(50))
def test_one_pass_equals_the_day_put_on_every_bar_in_turn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    size = rng.uniform(0, 2, 120) * (rng.random(120) < 0.7)
    returns = rng.normal(0.0005, 0.02, 120)
    equity = 100 * np.cumprod(1 + returns)

    def deepest(path: np.ndarray) -> float:
        line = np.r_[100.0, path]
        return float((1 - line / np.maximum.accumulate(line)).max())

    tried = [deepest(equity)]
    for j in range(1, 120):
        tried.append(deepest(np.r_[equity[:j], equity[j:] * (1 - 0.2 * size[j])]))
    found = worst_with(equity, size, 0.2, 100.0)
    assert found.fall == pytest.approx(max(tried), abs=1e-12)
    assert found.fall >= found.without == pytest.approx(tried[0], abs=1e-12)


def test_a_day_as_large_as_the_account_is_said() -> None:
    run = backtest(
        market("2020-01-01", "2020-12-31"),
        'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "qty": 2500}]',
    )
    text = str(how_bad(run, shock_pct=60))
    assert "Such a day would have taken the whole account." in text


def test_a_short_position_loses_on_a_rise() -> None:
    bars = market("2020-01-01", "2020-12-31")
    bars.loc[100:, ["open", "high", "low", "close"]] *= 1.10  # one rise of 10%
    bars.loc[100, ["open", "low"]] /= 1.10
    short = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "dir": "short"}]'
    found = how_bad(backtest(bars, short)).data["shock"]
    moves = bars["close"].pct_change()
    assert found["market"]["shock"] == pytest.approx(moves.max())
    assert found["market"]["seen_on"] == str(pd.to_datetime(bars["ts"][100], unit="s").date())
    assert found["named"]["worst_fall"] > found["named"]["without"]
    long = how_bad(backtest(bars)).data["shock"]
    assert long["market"]["shock"] == pytest.approx(-moves.min())
    both = 'trades = [{"entry_i": 0, "exit_i": 50}, {"entry_i": 50, "exit_i": 90, "dir": "short"}]'
    mixed = how_bad(backtest(bars, both)).data["shock"]
    assert mixed["market"]["shock"] == pytest.approx(moves.abs().max())


def test_a_long_and_a_short_of_one_value_lose_nothing() -> None:
    script = (
        'both = {"entry_i": 0, "exit_i": len(df) - 1, "qty": 100}\n'
        'trades = [both, {**both, "dir": "short"}]'
    )
    text = str(how_bad(backtest(market("2020-01-01", "2020-12-31"), script)))
    assert BALANCED in text and NEVER_HELD not in text and LOOKS_BACK not in text


def test_a_run_that_never_holds_over_a_close_says_so(walk400: pd.DataFrame) -> None:
    same_bar = 'trades = [{"entry_i": i, "exit_i": i, "exit": df.close[i]} for i in range(9)]'
    for script in (same_bar, "trades = []"):
        assert NEVER_HELD in str(how_bad(backtest(walk400, script)))


def test_a_script_that_drops_rows_is_read_at_its_own_closes(walk400: pd.DataFrame) -> None:
    whole = how_bad(backtest(walk400.iloc[50:].reset_index(drop=True))).data["shock"]["named"]
    dropped = "df.drop(index=range(50), inplace=True)\ndf.reset_index(drop=True, inplace=True)\n"
    found = how_bad(backtest(walk400, dropped + HOLD)).data["shock"]["named"]
    assert found["worst_fall"] == pytest.approx(whole["worst_fall"])
    assert found["on"] == whole["on"]


def test_a_script_that_changes_its_times_still_gets_the_rest(walk400: pd.DataFrame) -> None:
    text = str(how_bad(backtest(walk400, 'df["ts"] += 60\n' + HOLD), paths=100))
    assert "One day at the worst moment: not read, because this script changes the times" in text
    assert HINDSIGHT in text


@pytest.mark.parametrize("shock", [0, -3, 100.5, "big", None])
def test_a_shock_that_cannot_be_read_becomes_the_default(walk400, shock: object) -> None:
    text = str(how_bad(backtest(walk400), shock_pct=shock, paths=100))
    assert "shock_pct must be above 0 and at most 100, so 20 is used." in text
    assert "One extra day 20% against the position" in text
    assert read_rows()[-1]["options"]["shock_pct"] == 20


def test_hourly_bars_are_not_called_days(walk400: pd.DataFrame) -> None:
    hourly = walk400.assign(ts=1577836800 + np.arange(400) * 3600)
    text = str(how_bad(backtest(hourly, frame_="1h")))
    assert "One extra bar 20%" in text and "own worst bar" in text


# Known market falls.


def test_holding_shows_the_fall_and_a_run_that_stood_aside_shows_none() -> None:
    bars = market("2019-01-01", "2020-12-31")
    held, aside = backtest(bars), backtest(bars, ASIDE)
    dated = "Early 2020 (2020-02-19 to 2020-03-23)"
    line = f"{dated}: market -30.0%, strategy -30.0%, worst fall 30.0%, a position on 100% of"
    assert told(held, "Early 2020").startswith(line)
    assert told(aside, "Early 2020") == (
        f"{dated}: market -30.0%, strategy 0.0%, worst fall 0.0%, no position."
    )
    for run in (held, aside):
        assert told(run, "2008") == (
            "2008 crisis (2007-10-09 to 2009-03-09): no bars (this run starts on 2019-01-01)."
        )
        assert told(run, "2022") == (
            "2022 fall (2022-01-03 to 2022-10-12): no bars (this run ends on 2020-12-31)."
        )
        assert HINDSIGHT in str(how_bad(run))


def test_the_share_of_bars_with_a_position_by_hand() -> None:
    script = """import pandas as pd
day = pd.to_datetime(df["ts"], unit="s")
first, last = (int((day == d).to_numpy().argmax()) for d in ("2020-03-01", "2020-03-12"))
trades = [{"entry_i": first, "exit_i": last}]"""
    run = backtest(market("2019-01-01", "2020-12-31"), script)
    # 33 bars from 20 February to 23 March; in on 1 March, out at the open of 12 March.
    (found,) = [r for r in replay(load_run(run)) if r.window.name == "Early 2020"]
    assert found.held == pytest.approx(11 / 33)
    assert "a position on 33% of bars" in told(run, "Early 2020")


def test_a_late_start_has_no_bars_or_only_a_part() -> None:
    late = load_run(backtest(market("2017-01-02", "2020-12-31")))
    assert [r.why_not[:7] for r in replay(late)[:3]] == ["no bars"] * 3
    bars = market("2020-03-02", "2020-12-31")
    line = told(backtest(bars), "Early 2020")
    assert line.startswith(
        "Early 2020 (2020-02-19 to 2020-03-23; in part, from 2020-03-02): market -"
    )
    close = bars.set_index("ts")["close"]
    moved = close[at("2020-03-23")] / close[at("2020-03-02")] - 1
    assert f"market {moved:.1%}, strategy {moved:.1%}" in line
    ends = told(backtest(market("2019-01-01", "2020-03-02")), "Early 2020")
    assert "(2020-02-19 to 2020-03-23; in part, to 2020-03-02)" in ends
    one = told(backtest(market("2020-03-23", "2020-12-31")), "Early 2020")
    assert (
        one == "Early 2020 (2020-02-19 to 2020-03-23): one bar only, so there is no move to show."
    )


def test_a_day_without_a_bar_uses_the_bar_before_it() -> None:
    bars = market("2019-01-01", "2020-12-31")
    gone = bars["ts"].isin([at("2020-02-19"), at("2020-03-23")])
    left = bars[~gone].reset_index(drop=True)
    (found,) = [r for r in replay(load_run(backtest(left))) if r.window.name == "Early 2020"]
    close = bars.set_index("ts")["close"]
    assert found.part == ""
    assert found.market == pytest.approx(close[at("2020-03-22")] / close[at("2020-02-18")] - 1)
    assert found.strategy == pytest.approx(found.market)


def test_the_table_of_windows() -> None:
    assert [(w.name, w.first, w.last, w.crypto_only) for w in WINDOWS] == [
        ("2000 to 2002 fall", "2000-03-24", "2002-10-09", False),
        ("2008 crisis", "2007-10-09", "2009-03-09", False),
        ("2011 fall", "2011-04-29", "2011-10-03", False),
        ("Early 2020", "2020-02-19", "2020-03-23", False),
        ("2022 fall", "2022-01-03", "2022-10-12", False),
        ("2022 crypto fall", "2021-11-08", "2022-11-21", True),
    ]


def test_which_windows_count_for_a_market() -> None:
    every = np.arange(at("2023-01-01"), at("2023-12-31"), DAY)
    weekday = pd.to_datetime(every, unit="s").dayofweek
    stocks, currency = every[weekday < 5], every[weekday != 5]  # currencies also trade on Sunday
    assert [w.name for w in windows_of("SPY", stocks)] == [w.name for w in WINDOWS[:5]]
    assert len(windows_of("BTC/USD", every)) == 6
    assert len(windows_of("EUR/USD", currency)) == 5
    assert len(windows_of("BTC/USD", [])) == 5
    # Both signs are needed: a name without "/", or only a stray bar on a Saturday, is not a coin.
    assert len(windows_of("SPY", every)) == 5
    stray = np.sort(np.r_[currency, every[weekday == 5][:10]])
    assert len(windows_of("EUR/USD", stray)) == 5


def test_bars_after_a_window_do_not_change_its_line() -> None:
    bars = market("2019-01-01", "2020-12-31")
    changed = bars.copy()
    later = changed["ts"] > at("2020-03-23")
    changed.loc[later, ["open", "high", "low", "close"]] *= 3
    first, second = (told(backtest(b), "Early 2020") for b in (bars, changed))
    assert first == second


def test_an_account_that_was_gone_before_is_not_shown_as_flat() -> None:
    bars = market("2018-01-01", "2020-12-31")
    bars.loc[100:, ["open", "high", "low", "close"]] *= 0.5
    run = backtest(bars, 'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "qty": 4000}]')
    assert told(run, "Early 2020") == (
        "Early 2020 (2020-02-19 to 2020-03-23): the account was already gone."
    )


def test_all_six_windows_fit_in_a_short_text_and_one_row() -> None:
    days = np.arange(at("1999-01-01"), at("2023-06-01"), DAY)
    moves = np.random.default_rng(4).normal(0.0003, 0.02, len(days))
    bars = frame(days, 100 * np.exp(np.cumsum(moves)))
    in_and_out = 'trades = [{"entry_i": i, "exit_i": i + 7} for i in range(0, len(df) - 9, 10)]'
    run = backtest(bars, in_and_out, "BTC/USD", commission_pct=0.25)
    found = how_bad(run, fall_pct=-1, shock_pct=-1, paths=-1)  # each adds its sentence
    text = str(found)
    assert all(f"\n{w.name} ({w.first} to {w.last}): market " in text for w in WINDOWS)
    assert len(text) < 2950
    assert not set(re.findall(r"[a-z]+", text.lower())) & {*FORBIDDEN_WORDS, "ruin", "safe"}
    look = read_rows()[-1]
    assert (len(read_rows()), look["kind"], look["variants"]) == (2, "look", 0)
    assert look["options"] == {"run": 1, "fall_pct": 30, "paths": 1000, "shock_pct": 20}
    assert [r.window for r in found.data["known_falls"]] == list(WINDOWS)
