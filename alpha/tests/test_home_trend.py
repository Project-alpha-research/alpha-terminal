"""The Home trend reading: cases 1-12 of the home-trend order.

The expected values come from a plain formula written below with loops over Python floats and
`math`, not with pandas `ewm` or `rolling`, and not from pysystemtrade (the builder has neither
network nor pysystemtrade). So a slip in the pandas calls of `trend.py` shows up as a difference.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest
from alpha_terminal.home import trend
from alpha_terminal.home.bars import Panel
from alpha_terminal.home.trend import (
    FDM,
    FORECAST_CAP,
    FORECAST_SCALARS,
    SPEEDS,
    WARMUP_BARS,
    combined_forecast,
    ewmac_forecast,
    robust_vol,
    trend_tables,
)

DAYS = pd.date_range("2025-01-01", periods=320)
GOLD = pd.Series(
    [100 * math.exp(0.001 * t + 0.02 * math.sin(t / 7)) for t in range(320)], index=DAYS
)


# --- the independent plain formula -------------------------------------------------------------


def plain_ewma(x: list[float], span: int) -> list[float]:
    alpha = 2 / (span + 1)
    out = []
    for t in range(len(x)):
        weights = [(1 - alpha) ** i for i in range(t + 1)]
        out.append(sum(w * x[t - i] for i, w in enumerate(weights)) / sum(weights))
    return out


def plain_ew_std(obs: list[float], span: int) -> float | None:
    if len(obs) < 10:
        return None
    alpha = 2 / (span + 1)
    n = len(obs) - 1
    w = [(1 - alpha) ** (n - i) for i in range(len(obs))]
    total = sum(w)
    mean = sum(wi * xi for wi, xi in zip(w, obs, strict=True)) / total
    var = sum(wi * (xi - mean) ** 2 for wi, xi in zip(w, obs, strict=True)) / total
    var *= total**2 / (total**2 - sum(wi**2 for wi in w))
    return math.sqrt(var)


def plain_quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    place = q * (len(ordered) - 1)
    low = math.floor(place)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (place - low)


def plain_robust_vol(close: list[float]) -> list[float | None]:
    """Vol at each position of a close series, floored as the order says."""
    diffs = [None] + [close[t] - close[t - 1] for t in range(1, len(close))]
    vol: list[float | None] = []
    for t in range(len(close)):
        std = plain_ew_std([d for d in diffs[1 : t + 1]], 35)
        vol.append(None if std is None else max(std, 1e-10))
    floor = [0.0]
    for t in range(1, len(close)):
        window = [v for v in vol[max(0, t - 499) : t + 1] if v is not None]
        floor.append(plain_quantile(window, 0.05) if len(window) >= 100 else floor[-1])
    return [None if v is None else max(v, f) for v, f in zip(vol, floor, strict=True)]


def plain_forecast(close: list[float], fast: int, slow: int) -> list[float | None]:
    raw = [a - b for a, b in zip(plain_ewma(close, fast), plain_ewma(close, slow), strict=True)]
    vol = plain_robust_vol(close)
    scalar = {
        (2, 8): 10.6,
        (4, 16): 7.5,
        (8, 32): 5.3,
        (16, 64): 3.75,
        (32, 128): 2.65,
        (64, 256): 1.87,
    }[(fast, slow)]
    return [
        None if v is None else max(-20.0, min(20.0, r / v * scalar))
        for r, v in zip(raw, vol, strict=True)
    ]


GOLD_LIST = GOLD.tolist()
GOLD_DIFFS = GOLD.diff()


def line(count: int, first: float, step: float, end: str = "2026-12-04") -> pd.Series:
    days = pd.bdate_range(end=end, periods=count)
    return pd.Series([first + step * t for t in range(count)], index=days)


# --- cases 1 to 8 ------------------------------------------------------------------------------


def test_1_robust_vol_equals_the_plain_formula() -> None:
    got = robust_vol(GOLD_DIFFS)
    want = plain_robust_vol(GOLD_LIST)
    assert math.isnan(got.iloc[9]) and want[9] is None
    for position in (10, 150, 319):
        assert got.iloc[position] == pytest.approx(want[position], abs=1e-12, rel=0)


def test_2_each_speed_equals_the_plain_formula_at_positions_255_to_319() -> None:
    assert SPEEDS == ((2, 8), (4, 16), (8, 32), (16, 64), (32, 128), (64, 256))
    for fast, slow in SPEEDS:
        got = ewmac_forecast(GOLD, fast, slow)
        want = plain_forecast(GOLD_LIST, fast, slow)
        for position in range(255, 320):
            assert got.iloc[position] == pytest.approx(want[position], abs=1e-9, rel=0), (
                fast,
                slow,
                position,
            )


def test_3_the_combined_forecast_is_the_plain_mean_and_nan_in_the_warm_up() -> None:
    got = combined_forecast(GOLD)
    assert got.iloc[: WARMUP_BARS - 1].isna().all()
    plain = [plain_forecast(GOLD_LIST, f, s) for f, s in SPEEDS]
    for position in range(255, 320):
        mean = sum(p[position] for p in plain) / 6
        want = max(-20.0, min(20.0, mean * 1.0))
        assert got.iloc[position] == pytest.approx(want, abs=1e-9, rel=0), position


def test_4_a_constant_close_gives_no_forecast() -> None:
    flat = pd.Series(100.0, index=pd.date_range("2025-01-01", periods=300))
    got = combined_forecast(flat)
    assert (got.iloc[255:300].abs() < 0.01).all()


def test_5_a_steady_rise_is_capped_at_plus_20() -> None:
    rising = pd.Series(
        [100.0 + t for t in range(300)], index=pd.date_range("2025-01-01", periods=300)
    )
    got = combined_forecast(rising)
    assert got.iloc[255:300].to_numpy() == pytest.approx(20.0)
    assert got.max() <= FORECAST_CAP


def test_6_a_steady_fall_is_capped_at_minus_20() -> None:
    falling = pd.Series(
        [400.0 - t for t in range(300)], index=pd.date_range("2025-01-01", periods=300)
    )
    got = combined_forecast(falling)
    assert got.iloc[255:300].to_numpy() == pytest.approx(-20.0)


def test_7_the_speeds_are_averaged_into_one_number_never_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gives = dict(zip(SPEEDS, (20.0, 20.0, -20.0, 0.0, 0.0, 0.0), strict=True))
    monkeypatch.setattr(
        trend,
        "ewmac_forecast",
        lambda close, fast, slow: pd.Series(gives[(fast, slow)], index=close.index),
    )
    close = line(300, 100.0, 1.0)
    got = combined_forecast(close)
    assert got.iloc[255:].to_numpy() == pytest.approx(20 / 6 * FDM)
    panel = Panel(
        close.to_frame("AAA"),
        close.to_frame("AAA"),
        close.to_frame("AAA"),
        close.to_frame("AAA"),
        {"AAA": "stock"},
    )
    tables = trend_tables(panel, {})
    assert list(tables) == ["alpha_trend", "alpha_trend_breadth"]
    assert list(tables["alpha_trend"].columns) == ["AAA"]
    assert list(tables["alpha_trend_breadth"].columns) == ["all", "stock"]


def test_8_no_look_ahead_in_the_combined_forecast() -> None:
    later = GOLD.copy()
    later.iloc[300:] = later.iloc[300:] * 1.5
    short = combined_forecast(GOLD[:300])
    full = combined_forecast(later)
    pd.testing.assert_series_equal(short, full.iloc[:300])


def test_the_constants_are_the_ones_the_order_names() -> None:
    assert FORECAST_SCALARS == {
        (2, 8): 10.6,
        (4, 16): 7.5,
        (8, 32): 5.3,
        (16, 64): 3.75,
        (32, 128): 2.65,
        (64, 256): 1.87,
    }
    assert (FORECAST_CAP, FDM, WARMUP_BARS) == (20.0, 1.0, 256)


# --- cases 9 to 12 -----------------------------------------------------------------------------


def panel_of(markets: dict[str, tuple[str, pd.Series]]) -> Panel:
    index = pd.DatetimeIndex([])
    for _, close in markets.values():
        index = index.union(close.index)
    close = pd.DataFrame({s: c.reindex(index) for s, (_, c) in markets.items()}, index=index)
    return Panel(close, close, close, close, {s: k for s, (k, _) in markets.items()})


def three_stocks() -> dict[str, tuple[str, pd.Series]]:
    return {
        "AAA": ("stock", line(300, 100.0, 1.0)),
        "BBB": ("stock", line(300, 200.0, 2.0)),
        "CCC": ("stock", line(300, 400.0, -1.0)),
    }


def crypto_week(count: int = 300) -> pd.Series:
    days = pd.date_range(end="2026-12-04", periods=count)
    return pd.Series([100.0 + t for t in range(count)], index=days)


def test_9_breadth_is_the_share_of_markets_above_zero() -> None:
    tables = trend_tables(panel_of(three_stocks()), {})
    breadth = tables["alpha_trend_breadth"]
    assert breadth["all"].iloc[-1] == pytest.approx(200 / 3, abs=1e-9)
    pd.testing.assert_series_equal(breadth["stock"], breadth["all"], check_names=False)
    assert "crypto" not in breadth.columns


def test_10_a_stock_still_counts_on_a_crypto_only_weekend_row() -> None:
    markets = {**three_stocks(), "BTC/USD": ("crypto", crypto_week())}
    breadth = trend_tables(panel_of(markets), {})["alpha_trend_breadth"]
    saturday = pd.Timestamp("2026-11-28")
    assert saturday.day_of_week == 5
    row = breadth.loc[saturday]
    assert row["stock"] == pytest.approx(200 / 3, abs=1e-9)
    assert row["crypto"] == 100.0
    assert row["all"] == 75.0
    assert list(breadth.columns) == ["all", "stock", "crypto"]


def test_11_a_market_has_a_forecast_only_on_its_own_dates() -> None:
    own = line(300, 100.0, 1.0)
    markets = {"AAA": ("stock", own), "BTC/USD": ("crypto", crypto_week(420))}
    panel = panel_of(markets)
    assert len(panel.close.index) > len(own)
    column = trend_tables(panel, {})["alpha_trend"]["AAA"]
    assert (panel.close.index == column.index).all()
    assert column[~column.index.isin(own.index)].isna().all()
    assert column[own.index].iloc[255:].notna().all()


def test_12_no_look_ahead_in_the_tables() -> None:
    markets = {**three_stocks(), "BTC/USD": ("crypto", crypto_week())}
    changed = {}
    for symbol, (kind, close) in markets.items():
        later = close.copy()
        later.iloc[-10:] = 1.0  # a crash: the last 10 readings must feel it, the earlier ones not
        changed[symbol] = (kind, later)
    cut = min(close.index[-10] for _, close in markets.values())
    before = trend_tables(panel_of(markets), {})
    after = trend_tables(panel_of(changed), {})
    for name in before:
        pd.testing.assert_frame_equal(
            before[name].loc[: cut - pd.Timedelta(days=1)],
            after[name].loc[: cut - pd.Timedelta(days=1)],
        )
        assert not before[name].tail(10).equals(after[name].tail(10)), name
