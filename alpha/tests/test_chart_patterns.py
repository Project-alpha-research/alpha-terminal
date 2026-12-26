"""The four ALPHA chart indicators, through their `compute`, their routes and their entry point.

The expected values are worked by hand from the small fixtures below, never taken from the module.
Importing the module registers the four, so only the plug-in case needs the installed entry point.
"""

from __future__ import annotations

from importlib.metadata import entry_points

import alpha_terminal.chart_patterns  # noqa: F401  (registers the indicators)
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lse_terminal.contracts import compute
from lse_terminal.engine.server import create_app

from alpha_patterns import trendline_breakout

NAN = np.nan


def frame(close, high=None, low=None, open_=None) -> pd.DataFrame:
    close = np.asarray(close, float)
    return pd.DataFrame(
        {
            "ts": 1577836800 + 86400 * np.arange(close.size),
            "open": close if open_ is None else np.asarray(open_, float),
            "high": close if high is None else np.asarray(high, float),
            "low": close if low is None else np.asarray(low, float),
            "close": close,
            "volume": np.full(close.size, 1000.0),
        }
    )


def runs(*parts) -> list[float]:
    """`(value, count)` pairs spelled out bar by bar."""
    return [value for value, count in parts for _ in range(count)]


def swing_bars() -> pd.DataFrame:
    high = np.array([10, 11, 15, 12, 11, 12, 13, 18, 14, 13, 12, 13, 14], float)
    return frame(high - 1, high=high, low=high - 2)


def turn_bars() -> pd.DataFrame:
    close = np.array([100, 105, 110, 120, 118, 106, 100, 95, 98, 104, 108, 115, 112], float)
    return frame(close, high=close + 1, low=close - 1)


def random_bars(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = np.concatenate(([100.0], close[:-1]))
    spread = np.abs(rng.normal(0, 0.005, (n, 2)))
    high = np.maximum(open_, close) * (1 + spread[:, 0])
    low = np.minimum(open_, close) * (1 - spread[:, 1])
    return frame(close, high=high, low=low, open_=open_)


SWINGS = pd.DataFrame(
    {
        "swing_high": runs((NAN, 4), (15, 5), (18, 4)),
        "swing_low": runs((NAN, 6), (9, 6), (10, 1)),
    },
    dtype="float64",
)
TURNS = pd.DataFrame(
    {"dc_high": runs((NAN, 5), (121, 8)), "dc_low": runs((NAN, 9), (94, 4))}, dtype="float64"
)
FIB_NAMES = ["0.236", "0.382", "0.5", "0.618", "0.786"]
FIB_STEPS = [
    ([NAN] * 5, 6),
    ([10.416, 11.292, 12.0, 12.708, 13.716], 3),
    ([15.876, 14.562, 13.5, 12.438, 10.926], 3),
    ([11.888, 13.056, 14.0, 14.944, 16.288], 1),
]


def test_swings_start_at_the_confirmation_bar():
    out = compute("alpha_swings", swing_bars(), lookback=2)
    pd.testing.assert_frame_equal(out, SWINGS)
    cut = compute("alpha_swings", swing_bars().iloc[:11], lookback=2)
    pd.testing.assert_frame_equal(cut, SWINGS.iloc[:11])


def test_directional_change_starts_at_the_confirming_close():
    out = compute("alpha_directional_change", turn_bars(), sigma_pct=10.0)
    pd.testing.assert_frame_equal(out, TURNS)
    cut = compute("alpha_directional_change", turn_bars().iloc[:9], sigma_pct=10.0)
    pd.testing.assert_frame_equal(cut, TURNS.iloc[:9])


def test_fib_levels_follow_the_last_confirmed_leg():
    out = compute("alpha_fib", swing_bars(), lookback=2)
    rows = [row for row, count in FIB_STEPS for _ in range(count)]
    expected = pd.DataFrame(rows, columns=FIB_NAMES, dtype="float64")
    pd.testing.assert_frame_equal(out, expected, rtol=1e-9)


def test_trend_lines_of_a_straight_log_series_are_the_series():
    bars = frame(100 * 1.01 ** np.arange(20))
    out = compute("alpha_trendlines", bars, lookback=6)
    assert list(out.columns) == ["support", "resistance"]
    assert out.iloc[:6].isna().all().all()
    for column in out.columns:
        np.testing.assert_allclose(out[column].iloc[6:], bars["close"].iloc[6:], rtol=1e-4)


def test_trend_lines_are_the_carried_fit_in_log_price():
    bars = random_bars()
    out = compute("alpha_trendlines", bars, lookback=20)
    carried = trendline_breakout(np.log(bars["close"].to_numpy()), lookback=20)
    for column, line in (("support", carried.support), ("resistance", carried.resistance)):
        np.testing.assert_allclose(out[column], np.exp(line), rtol=1e-12, equal_nan=True)
        assert out[column].iloc[:20].isna().all()
        assert np.isfinite(out[column]).sum() == 280


GUARDED = [
    ("alpha_swings", {"lookback": 3}),
    ("alpha_directional_change", {"sigma_pct": 3.0}),
    ("alpha_trendlines", {"lookback": 20}),
    ("alpha_fib", {"lookback": 3}),
]


@pytest.mark.parametrize(("name", "params"), GUARDED)
def test_no_look_ahead_when_the_series_is_cut_or_later_bars_change(name, params):
    bars = random_bars()
    full = compute(name, bars, **params)
    assert np.isfinite(full).any().all()
    for n in (60, 150, 250, 299):
        cut = compute(name, bars.iloc[:n], **params)
        pd.testing.assert_frame_equal(cut, full.iloc[:n], check_exact=True)
    changed = bars.copy()
    changed.loc[200:, ["open", "high", "low", "close"]] *= 3
    later = compute(name, changed, **params)
    pd.testing.assert_frame_equal(later.iloc[:200], full.iloc[:200], check_exact=True)


@pytest.mark.parametrize("name", ["alpha_swings", "alpha_directional_change", "alpha_fib"])
def test_flat_bars_draw_nothing(name):
    flat = frame([100] * 20, high=[101] * 20, low=[99] * 20)
    assert compute(name, flat).isna().all().all()


FOUR = [
    ("alpha_swings", "ALPHA Swings", {"lookback": 2}, ["swing_high", "swing_low"]),
    ("alpha_directional_change", "ALPHA Directional Change", {"sigma_pct": 10.0},
     ["dc_high", "dc_low"]),
    ("alpha_trendlines", "ALPHA Trend Lines", {"lookback": 5}, ["support", "resistance"]),
    ("alpha_fib", "ALPHA Fib Levels", {"lookback": 2}, FIB_NAMES),
]  # fmt: skip


@pytest.mark.parametrize(("name", "title", "params", "columns"), FOUR)
def test_a_bad_bar_is_one_plain_sentence(name, title, params, columns):
    bars = swing_bars()
    bars.loc[3, "open"] = 99.0
    with pytest.raises(ValueError) as error:
        compute(name, bars, **params)
    assert str(error.value) == (
        f"{title} cannot draw these bars: OHLCV has an open outside its bar range. "
        "Fix that bar's prices first."
    )


@pytest.mark.parametrize(("name", "title", "params", "columns"), FOUR)
def test_a_short_series_draws_nothing(name, title, params, columns):
    for size in (1, 5) if name == "alpha_trendlines" else (1,):
        out = compute(name, swing_bars().iloc[:size], **params)
        assert list(out.columns) == columns
        assert len(out) == size
        assert out.isna().all().all()


def test_a_missing_volume_changes_nothing():
    bars = swing_bars()
    bars.loc[3, "volume"] = NAN
    pd.testing.assert_frame_equal(compute("alpha_swings", bars, lookback=2), SWINGS)


def test_parameters_outside_their_range_are_refused():
    with pytest.raises(ValueError, match="alpha_swings: lookback=0 below minimum 1"):
        compute("alpha_swings", swing_bars(), lookback=0)
    with pytest.raises(ValueError, match="change: sigma_pct=60.0 above maximum 50.0"):
        compute("alpha_directional_change", swing_bars(), sigma_pct=60.0)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(), base_url="http://127.0.0.1")


def test_the_indicator_list_holds_the_four(client):
    listed = client.get("/api/indicators").json()
    # `test_chart_patterns_more.py` holds the whole list of ours, with the ten others.
    ours = [spec for spec in listed if spec["name"] in {name for name, *_ in FOUR}]

    def lookback(default, low, high):
        return {"lookback": {"type": "int", "default": default, "min": low, "max": high}}

    sigma = {"sigma_pct": {"type": "float", "default": 5.0, "min": 0.1, "max": 50.0}}
    assert [(s["name"], s["title"], s["params"]) for s in ours] == [
        ("alpha_directional_change", "ALPHA Directional Change", sigma),
        ("alpha_fib", "ALPHA Fib Levels", lookback(5, 1, 50)),
        ("alpha_swings", "ALPHA Swings", lookback(5, 1, 50)),
        ("alpha_trendlines", "ALPHA Trend Lines", lookback(30, 5, 300)),
    ]
    assert all(s["overlay"] is True and s["styles"] == {} for s in ours)


def test_the_candles_route_draws_what_compute_returns(client):
    response = client.get(
        "/api/candles",
        params={
            "provider": "demo",
            "symbol": "DEMO:BTC",
            "timeframe": "1h",
            "limit": 300,
            "indicators": "alpha_swings,alpha_directional_change:sigma_pct=1,"
            "alpha_trendlines,alpha_fib",
        },
    )
    assert response.status_code == 200
    body = response.json()
    bars = pd.DataFrame(body["candles"], columns=["ts", "open", "high", "low", "close", "volume"])
    drawn = body["indicators"]
    asked = {
        "alpha_swings": ("alpha_swings", {}, ["swing_high", "swing_low"]),
        "alpha_directional_change(sigma_pct=1)": (
            "alpha_directional_change",
            {"sigma_pct": 1},
            ["dc_high", "dc_low"],
        ),
        "alpha_trendlines": ("alpha_trendlines", {}, ["support", "resistance"]),
        "alpha_fib": ("alpha_fib", {}, FIB_NAMES),
    }
    assert set(drawn) == set(asked)
    for key, (name, params, columns) in asked.items():
        assert drawn[key]["overlay"] is True
        assert set(drawn[key]["series"]) == set(columns)
        out = compute(name, bars, **params)
        for column in columns:
            line = drawn[key]["series"][column]
            assert line["kind"] == "line"
            finite = np.isfinite(out[column])
            expected = np.column_stack([bars["ts"][finite], out[column][finite]])
            points = np.asarray(line["points"], float).reshape(-1, 2)
            np.testing.assert_allclose(points, expected, rtol=1e-9)


def test_their_terminal_loads_the_plug_in(client):
    found = entry_points(group="lse_terminal.indicators")
    ours = [(e.name, e.value) for e in found if e.name == "alpha-chart-patterns"]
    assert ours == [("alpha-chart-patterns", "alpha_terminal.chart_patterns")]
    assert client.app.state.registry.plugin_errors == []
