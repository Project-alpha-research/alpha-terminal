"""The trend records of the library on drawn bars; expected trades are worked out by hand."""

from __future__ import annotations

import tomllib

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.ideas import steps
from alpha_terminal.ideas.library import PUBLISHED_DIR


def trades(name: str, df: pd.DataFrame, **params: object) -> list[dict]:
    record = tomllib.loads((PUBLISHED_DIR / f"{name}.toml").read_text(encoding="utf-8"))
    space = {"df": df.copy(), "params": params}
    exec(compile(record["run"]["code"], name, "exec"), space)
    return space["trades"]


def bars(closes: np.ndarray, first: str = "2015-01-01", freq: str = "D") -> pd.DataFrame:
    days = pd.date_range(first, periods=len(closes), freq=freq)
    prices = {name: closes.astype(float) for name in ("open", "high", "low", "close")}
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": 1.0})


def monthly(values: list[float], first: str = "2015-01-01") -> pd.DataFrame:
    """One bar a day; the close holds one value for a whole month."""
    months = pd.period_range(first, periods=len(values), freq="M")
    days = pd.date_range(months[0].start_time, months[-1].end_time.normalize(), freq="D")
    return bars(pd.Series(values, index=months).reindex(days.to_period("M")).to_numpy(), first)


def day(df: pd.DataFrame, i: int) -> str:
    return f"{pd.to_datetime(df['ts'], unit='s')[i]:%Y-%m-%d}"


def test_ten_month_average_acts_after_the_month_has_ended() -> None:
    # Ten months at 100, then 110 in November and 90 in December: the mean of ten is 101, then 100.
    df = monthly([100.0] * 10 + [110.0, 90.0, 90.0])
    got = trades("tactical-trend-10-month", df)
    # November is over on the bar of 1 December, so the fill is the open of the 2nd.
    assert [(day(df, t["entry_i"]), day(df, t["exit_i"])) for t in got] == [
        ("2015-12-02", "2016-01-02")
    ]


def test_twelve_months_looks_252_bars_back() -> None:
    closes = np.r_[np.full(252, 100.0), 101.0, 101.0, 99.0, 99.0, 99.0]
    assert trades("time-series-momentum", bars(closes)) == [{"entry_i": 253, "exit_i": 255}]


def test_three_speeds_hold_a_third_each() -> None:
    # A year at 100, a rise to 110, and 30 bars later a small fall: only the month's look is down.
    closes = np.r_[np.full(253, 100.0), np.full(30, 110.0), np.full(10, 109.0)]
    got = trades("trend-three-speeds", bars(closes))
    # Bar 253 rises over all three looks: three steps at bar 254. At bar 274 the close of 21 bars
    # before is 110 too, no longer lower: one step leaves at bar 275.
    assert [t["entry_i"] for t in got] == [254, 254, 254]
    assert sorted(t["exit_i"] for t in got) == [275, 292, 292]


def test_dual_momentum_needs_the_better_year_and_a_rise(monkeypatch: pytest.MonkeyPatch) -> None:
    rival = monthly([100.0] * 12 + [105.0, 120.0, 80.0, 80.0])
    monkeypatch.setattr(steps, "stored_bars", lambda symbol: rival)
    own = monthly([100.0] * 12 + [110.0, 110.0, 95.0, 95.0])
    got = trades("dual-momentum", own)
    # January +10% against +5%: held in February. February +10% against +20%: out in March.
    # March -5% against -20%: better, but it fell, so cash.
    assert [(day(own, t["entry_i"]), day(own, t["exit_i"])) for t in got] == [
        ("2016-02-02", "2016-03-02")
    ]


def test_the_change_of_a_constant_forecast_adds_nothing() -> None:
    flat = bars(np.full(700, 100.0))
    assert trades("forecast-ladder", flat) == trades("forecast-ladder-change", flat) == []


def test_a_steady_rise_fills_the_ladder_and_a_fall_leaves_it_empty() -> None:
    noise = np.random.default_rng(1).normal(0, 0.004, 900)
    rise = bars(100 * np.exp(np.cumsum(0.003 + noise)))
    fall = bars(100 * np.exp(np.cumsum(-0.003 + noise)))
    for name in ("forecast-one-speed", "forecast-ladder"):
        held = [t for t in trades(name, rise) if t["entry_i"] <= 600 < t["exit_i"]]
        assert len(held) >= 8
        assert trades(name, fall) == []


def test_a_wild_month_cuts_the_position() -> None:
    noise = np.random.default_rng(2).normal(0, 1, 700)
    size = np.where(np.arange(700) >= 600, 0.03, 0.01)
    df = bars(100 * np.exp(np.cumsum(noise * size)))
    got = trades("volatility-timing", df)

    def held(bar: int) -> int:
        return sum(t["entry_i"] <= bar < t["exit_i"] for t in got)

    # Three times the usual move is nine times the variance: about a ninth is held.
    assert held(590) >= 6 and held(650) <= 3


def test_five_averages_hold_a_fifth_each() -> None:
    closes = np.r_[np.full(110, 100.0), 101.0, np.full(6, 101.0)]
    got = trades("bitcoin-averages", bars(closes))
    # At bar 110 the close is above all five; from bar 114 the average of 5 bars is 101 itself.
    assert [t["entry_i"] for t in got] == [111] * 5
    assert sorted(t["exit_i"] for t in got) == [115, 116, 116, 116, 116]
