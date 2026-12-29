"""The ten further ALPHA chart indicators, through `compute`, the terminal's list and its routes.

Each planted series holds one pattern whose level and known bar are worked out from how the series
was made. The cut test is the look-ahead proof: the first `k` bars alone give the same `k` values.
"""

from __future__ import annotations

import inspect
import time

import alpha_terminal.chart_patterns  # noqa: F401  (registers the indicators, these ten included)
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import chart_patterns_more
from alpha_terminal.alpha_panel import load_tools
from fastapi.testclient import TestClient
from lse_terminal.contracts import compute
from lse_terminal.engine.server import create_app

from alpha_patterns import (
    OHLCV,
    FlagPattern,
    detect_flags_trendline,
    detect_wedges,
    geometric_brownian_series,
    inject_head_shoulders,
    inject_triple_tap,
    inject_wedge,
)

NAN = np.nan


def table(bars: OHLCV) -> pd.DataFrame:
    """The bars as the terminal hands them to an indicator."""
    prices = {name: getattr(bars, name) for name in ("open", "high", "low", "close", "volume")}
    return pd.DataFrame({"ts": 1577836800 + 86400 * np.arange(len(bars)), **prices})


def closes_only(closes) -> pd.DataFrame:
    c = np.asarray(closes, float)
    return table(OHLCV(np.arange(c.size, dtype=float), c, c, c, c, np.full(c.size, 1000.0)))


def walk(n: int = 1200, seed: int = 7) -> pd.DataFrame:
    return table(geometric_brownian_series(n, start=100.0, vol_per_bar=0.02, seed=seed))


def mirrored(df: pd.DataFrame) -> pd.DataFrame:
    """The same shape upside down: each price becomes one over it."""
    out = df.copy()
    out["open"], out["close"] = 1 / df["open"], 1 / df["close"]
    out["high"], out["low"] = 1 / df["low"], 1 / df["high"]
    return out


NEWEST = "(newest 1,500 bars)"
# name: (title, drawn on price, columns)
TEN = {
    "alpha_flags": ("ALPHA Flags", True, ["flag_bullish", "flag_bearish"]),
    "alpha_head_shoulders": (
        f"ALPHA Head and Shoulders {NEWEST}",
        True,
        ["hs_bullish", "hs_bearish"],
    ),
    "alpha_harmonics": ("ALPHA Harmonics", True, ["harmonic_bullish", "harmonic_bearish"]),
    "alpha_wedges": ("ALPHA Wedges", True, ["wedge_bullish", "wedge_bearish"]),
    "alpha_triple_tap": ("ALPHA Triple Tap", True, ["triple_tap_bullish", "triple_tap_bearish"]),
    "alpha_support_resistance": (
        f"ALPHA Support and Resistance {NEWEST}",
        True,
        ["support", "resistance"],
    ),
    "alpha_cmma": ("ALPHA CMMA", False, ["cmma"]),
    "alpha_hawkes": ("ALPHA Hawkes Volatility", False, ["hawkes"]),
    "alpha_volume_spread": ("ALPHA Volume Spread", False, ["volume_spread"]),
    "alpha_entropy": ("ALPHA Permutation Entropy", False, ["entropy"]),
}


@pytest.mark.parametrize("name", TEN)
def test_later_bars_move_nothing(name):
    bars = walk()
    full = compute(name, bars)
    assert list(full.columns) == TEN[name][2]
    assert np.isfinite(full).any().all()
    for k in (150, 347, 512, 733, 901, 1150):
        cut = compute(name, bars.iloc[:k])
        pd.testing.assert_frame_equal(cut, full.iloc[:k], check_exact=True)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("alpha_flags", {}),
        ("alpha_head_shoulders", {}),
        ("alpha_harmonics", {}),
        ("alpha_wedges", {}),
        ("alpha_wedges", {"unbroken_only": 1}),
        ("alpha_triple_tap", {}),
        ("alpha_triple_tap", {"unbroken_only": 1}),
    ],
)
def test_each_bar_shows_what_was_known_at_its_close(name, params):
    # Cut at every bar: a detector that waits for one more bar, or changes its choice, shows here.
    bars = walk(400, seed=3)
    full = compute(name, bars, **params)
    assert np.isfinite(full).any().any()
    live = [compute(name, bars.iloc[: k + 1], **params).iloc[-1] for k in range(20, 400)]
    pd.testing.assert_frame_equal(
        pd.DataFrame(live).reset_index(drop=True),
        full.iloc[20:].reset_index(drop=True),
        check_exact=True,
    )


@pytest.mark.parametrize("name", ["alpha_head_shoulders", "alpha_support_resistance"])
def test_the_newest_1500_bars_do_not_move_when_their_window_slides(name):
    bars = walk(2600)
    full = compute(name, bars)
    assert full.iloc[:1100].isna().all().all()
    assert np.isfinite(full.iloc[1100:]).any().all()
    earlier = compute(name, bars.iloc[:2300])
    pd.testing.assert_frame_equal(earlier.iloc[1100:], full.iloc[1100:2300], rtol=1e-9)


def check_level(name, df, column, known, level, rel=1e-9, **params):
    """Nothing is drawn before `known`; the level is there from that bar, for 60 bars at most."""
    out = compute(name, df, **params)
    assert out[column].iloc[:known].isna().all()
    held = out[column].iloc[known : known + 60]
    np.testing.assert_allclose(held, level, rtol=rel)
    assert out[column].iloc[known + 60 :].isna().all()
    live = compute(name, df.iloc[: known + 1], **params)
    assert live[column].iloc[known] == held.iloc[0]
    return out


# A base at bar 5, a pole to 1.20 at bar 25, a flag that falls faster each bar, a close above at 29.
FLAG = np.concatenate(
    [
        [1.06, 1.04, 1.02, 1.01, 1.005],
        1.0 + 0.01 * np.arange(21),
        [1.19, 1.17, 1.13],
        1.25 + 0.01 * np.arange(80),
    ]
)


def test_a_flag_draws_its_breakout_close():
    up = closes_only(FLAG)
    out = check_level("alpha_flags", up, "flag_bullish", 29, 1.25, order=3)
    assert out["flag_bearish"].isna().all()
    out = check_level("alpha_flags", mirrored(up), "flag_bearish", 29, 1 / 1.25, order=3)
    assert out["flag_bullish"].isna().all()


def beyond(flag: FlagPattern, closes: np.ndarray, bar: int) -> bool:
    """The close of `bar` has left the flag, by the flag's own line at that bar."""
    since, log_close = bar - flag.tip_index, np.log(closes[bar])
    if flag.bullish:
        return bool(log_close > flag.resist_intercept + flag.resist_slope * since)
    return bool(log_close < flag.support_intercept + flag.support_slope * since)


def test_each_flag_mark_stands_on_a_close_beyond_the_line():
    marks = too_early = 0
    for seed in range(20):
        bars = walk(1000, seed=seed)
        closes = bars["close"].to_numpy()
        flags = detect_flags_trendline(np.log(closes), order=10)
        too_early += sum(not beyond(flag, closes, flag.confirmed_index) for flag in flags)
        out = compute("alpha_flags", bars)
        for column, bullish in (("flag_bullish", True), ("flag_bearish", False)):
            level = out[column].to_numpy()
            starts = np.flatnonzero(np.isfinite(level) & (level != np.r_[NAN, level[:-1]]))
            for bar in starts:
                marks += 1
                assert level[bar] == closes[bar]
                assert any(
                    flag.bullish == bullish
                    and 0 <= bar - flag.confirmed_index <= 10
                    and beyond(flag, closes, bar)
                    for flag in flags
                ), (seed, bar)
    assert marks > 100
    assert too_early > 0  # the detector's own bar is not always beyond the line


@pytest.mark.parametrize("bullish", [True, False])
@pytest.mark.parametrize(("leaves_at", "marked"), [(15, True), (17, True), (25, True), (26, False)])
def test_a_flag_waits_ten_bars_for_the_close_that_leaves_it(
    monkeypatch, bullish, leaves_at, marked
):
    # Tip at bar 10 and a level line at 100: the detector says bar 15, whatever the closes do.
    level = np.log(100.0)
    flag = FlagPattern(
        bullish=bullish,
        pennant=False,
        base_index=0,
        base_price=level - 0.1,
        tip_index=10,
        tip_price=level,
        confirmed_index=15,
        confirmed_price=level,
        flag_width=5,
        flag_height=0.01,
        pole_width=10,
        pole_height=0.1,
        support_slope=0.0,
        support_intercept=level,
        resist_slope=0.0,
        resist_intercept=level,
    )
    monkeypatch.setattr(
        chart_patterns_more,
        "detect_flags_trendline",
        lambda values, order: [flag] if len(values) > flag.confirmed_index else [],
    )
    closes = np.full(100, 99.0)
    closes[16] = 99.5
    closes[leaves_at:] = 101.0
    if not bullish:
        closes = 10000.0 / closes
    column = "flag_bullish" if bullish else "flag_bearish"
    df = closes_only(closes)
    if marked:
        check_level("alpha_flags", df, column, leaves_at, closes[leaves_at])
    else:
        assert compute("alpha_flags", df).isna().all().all()
    # The bars end before the close that leaves the flag: nothing is drawn yet.
    assert compute("alpha_flags", df.iloc[:leaves_at]).isna().all().all()


@pytest.mark.parametrize("direction", ["bullish", "bearish"])
def test_head_and_shoulders_draws_the_neckline(direction):
    # Shoulders at bars 80 and 360 and the head at 220, on straight legs: known 5 bars after 360.
    bars, anchors = inject_head_shoulders(direction=direction, noise=0.0)
    df = table(bars)
    side = "high" if direction == "bullish" else "low"
    first, second = (float(df[side][anchors[key]]) for key in ("n1", "n2"))
    slope = (second - first) / (anchors["n2"] - anchors["n1"])
    neckline = second + slope * (365 - anchors["n2"])
    out = check_level("alpha_head_shoulders", df, f"hs_{direction}", 365, neckline)
    other = {"bullish": "bearish", "bearish": "bullish"}[direction]
    assert out[f"hs_{other}"].isna().all()


# X 1.00, A 1.10, B 0.618 back, C half of AB back, D 0.786 of XA at bar 11: a Gartley by its ratios.
GARTLEY = [1.05, 1.02, 1.00, 1.03, 1.06, 1.10, 1.07, 1.0382, 1.055, 1.0691, 1.045, 1.0214]


def test_a_harmonic_draws_the_price_of_d_on_the_bar_that_prints_it():
    df = closes_only([*GARTLEY, *([1.0214] * 80)])
    out = check_level("alpha_harmonics", df, "harmonic_bullish", 11, 1.0214, sigma_pct=1.0)
    assert out["harmonic_bearish"].isna().all()


@pytest.mark.parametrize(
    ("kind", "drawn"),
    [("falling", ["bullish"]), ("rising", ["bearish"]), ("symmetrical", ["bullish", "bearish"])],
)
def test_a_wedge_draws_the_line_that_price_must_close_beyond(kind, drawn):
    bars, truth = inject_wedge(kind=kind)
    known = max(*truth.highs, *truth.lows) + 5
    out = compute("alpha_wedges", table(bars))
    for direction, side, pivots in (
        ("bullish", bars.high, truth.highs),
        ("bearish", bars.low, truth.lows),
    ):
        column = out[f"wedge_{direction}"]
        if direction not in drawn:
            assert column.isna().all()
            continue
        first, last = np.log(side[pivots[-2]]), np.log(side[pivots[-1]])
        line = np.exp(last + (last - first) / (pivots[-1] - pivots[-2]) * (known - pivots[-1]))
        np.testing.assert_allclose(column.iloc[known : known + 5], line, rtol=1e-9)
        assert column.iloc[known - 1] != column.iloc[known]


def test_three_taps_draw_the_defended_level():
    # Taps of 1.0 at bars 60, 160 and 260: the third is known 5 bars later.
    bars, _ = inject_triple_tap(noise=0.0, tap_jitter=0.001)
    df = table(bars)
    level = df["low"][[60, 160, 260]].mean()
    out = check_level("alpha_triple_tap", df, "triple_tap_bullish", 265, level)
    assert out["triple_tap_bearish"].isna().all()
    out = check_level("alpha_triple_tap", mirrored(df), "triple_tap_bearish", 265, 1 / level)
    assert out["triple_tap_bullish"].isna().all()


@pytest.mark.parametrize(("between", "drawn_unbroken"), [(97.0, False), (99.0, True)])
@pytest.mark.parametrize("side", ["bullish", "bearish"])
def test_a_close_between_the_taps_may_have_broken_the_level(side, between, drawn_unbroken):
    # Lows of 100 at bars 20, 50 and 80, and one close at bar 35. The third is known at bar 85.
    closes = 100.0 + np.min([abs(np.arange(100) - tap) for tap in (20, 50, 80)], axis=0)
    closes[35] = between
    df, level = closes_only(closes), 100.0
    if side == "bearish":
        df, level = mirrored(df), 1 / level
    column = f"triple_tap_{side}"
    check_level("alpha_triple_tap", df, column, 85, level)
    if drawn_unbroken:
        check_level("alpha_triple_tap", df, column, 85, level, unbroken_only=1)
    else:
        assert compute("alpha_triple_tap", df, unbroken_only=1).isna().all().all()


# Pivots at bars 30, 70, 110 and 150: the one wedge is known at bar 155, and the bars end there.
def four_pivots(**shape) -> OHLCV:
    bars, _ = inject_wedge(kind="symmetrical", n_pivots=4, noise=0.0, **shape)
    return bars


def test_a_wedge_that_price_has_left_is_drawn_unless_asked_not_to():
    inside = table(four_pivots()).iloc[:156]
    for unbroken_only in (0, 1):
        out = compute("alpha_wedges", inside, unbroken_only=unbroken_only)
        assert np.isfinite(out.iloc[155]).all()
        assert out.iloc[:155].isna().all().all()
    left = inside.copy()
    left.loc[153, ["high", "close"]] = 1.05 * out["wedge_bullish"].iloc[155]
    pd.testing.assert_frame_equal(compute("alpha_wedges", left), out)
    assert compute("alpha_wedges", left, unbroken_only=1).isna().all().all()


def test_lines_that_crossed_before_the_confirming_bar_are_no_wedge():
    bars = four_pivots(apex_bar=152, break_bar=153, inset=0.0005).slice(0, 157)
    (wedge,) = detect_wedges(bars)
    assert (wedge.end_index, wedge.confirmed_index) == (150, 155)
    assert 150 < wedge.apex_index < 155
    assert compute("alpha_wedges", table(bars)).isna().all().all()


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("alpha_triple_tap", "a close may have broken the level between the taps"),
        ("alpha_wedges", "price may already have left it"),
        ("alpha_support_resistance", "newer closes count more"),
    ],
)
def test_the_docstring_and_the_list_of_tools_say_what_is_drawn(name, said):
    tool = next(t for t in load_tools() if t.call.endswith(f":{name}"))
    assert said in tool.what
    assert said in inspect.getdoc(getattr(chart_patterns_more, name)).replace("\n", " ").lower()


def test_support_and_resistance_are_the_prices_where_closes_gather():
    # Price rests at 100 and at 110 by turns, ten bars each, with one bar at 105 on the way.
    low = [100.0, 100.1, 99.9, 100.0, 100.0, 100.1, 99.9, 100.0, 100.0, 105.0]
    closes = np.tile([*low, *(210.0 - np.array(low))], 8)
    out = compute("alpha_support_resistance", closes_only(closes), lookback=40, atr_mult=0.1)
    assert out.iloc[:40].isna().all().all()
    between = out[closes == 105.0].iloc[4:]
    np.testing.assert_allclose(between["support"], 100.0, atol=0.2)
    np.testing.assert_allclose(between["resistance"], 110.0, atol=0.2)


def test_closes_that_do_not_move_are_one_plain_sentence():
    with pytest.raises(ValueError) as error:
        compute("alpha_support_resistance", closes_only([100.0] * 60), lookback=20)
    assert str(error.value) == (
        "ALPHA Support and Resistance cannot draw a market whose close did not move for 20 bars. "
        "Use a longer lookback."
    )


def test_cmma_is_the_distance_from_the_mean_in_true_ranges():
    # Close rises 1 a bar with no range of its own: the true range is 1, and the mean of the last
    # 4 closes is 1.5 below the close.
    out = compute("alpha_cmma", closes_only(np.arange(100.0, 130.0)), lookback=4, atr_lookback=5)
    assert out["cmma"].iloc[:4].isna().all()
    np.testing.assert_allclose(out["cmma"].iloc[5:], 1.5 / 2.0, rtol=1e-9)


def test_hawkes_of_a_steady_range_settles_at_its_sum():
    # A range that is always its own average feeds 1 a bar: kappa / (1 - exp(-kappa)) in the end.
    n = 200
    flat = np.full(n, 100.0)
    bars = OHLCV(np.arange(n, dtype=float), flat, flat * 1.01, flat / 1.01, flat, np.ones(n))
    out = compute("alpha_hawkes", table(bars), kappa=0.3, atr_lookback=10)["hawkes"]
    assert out.iloc[:9].isna().all()
    assert out.iloc[9] == pytest.approx(0.3)
    assert out.iloc[-1] == pytest.approx(0.3 / (1 - np.exp(-0.3)))


def test_volume_spread_shows_a_range_that_its_volume_does_not_explain():
    rng = np.random.default_rng(5)
    n = 200
    volume = 1000.0 * rng.uniform(0.5, 1.5, n)
    half = volume / 1000.0
    half[150] *= 3  # a wide bar on ordinary volume
    flat = np.full(n, 100.0)
    bars = OHLCV(np.arange(n, dtype=float), flat, flat + half, flat - half, flat, volume)
    out = compute("alpha_volume_spread", table(bars), norm_lookback=30)["volume_spread"]
    assert out.iloc[:60].isna().all()
    assert out.iloc[60:].idxmax() == 150


def test_entropy_is_zero_for_a_rising_line_and_high_for_noise():
    line = compute("alpha_entropy", closes_only(np.arange(100.0, 300.0)))["entropy"]
    np.testing.assert_allclose(line.dropna(), 0.0, atol=1e-12)
    noise = closes_only(np.random.default_rng(1).uniform(90, 110, 400))
    assert compute("alpha_entropy", noise)["entropy"].dropna().min() > 0.9


@pytest.mark.parametrize("missing", [0.0, NAN])
def test_a_market_without_volume_is_one_plain_sentence(missing):
    bars = walk().assign(volume=missing)
    with pytest.raises(ValueError) as error:
        compute("alpha_volume_spread", bars)
    assert str(error.value) == "ALPHA Volume Spread needs volume, and this market has none."
    for name in set(TEN) - {"alpha_volume_spread"}:
        assert np.isfinite(compute(name, bars)).any().any()


@pytest.mark.parametrize("name", TEN)
@pytest.mark.parametrize("size", [0, 1, 2, 10])
def test_too_few_bars_draw_an_empty_line(name, size):
    out = compute(name, walk(20).iloc[:size])
    assert list(out.columns) == TEN[name][2]
    assert len(out) == size
    assert out.isna().all().all()


@pytest.mark.parametrize("name", TEN)
def test_5000_bars_take_under_a_second_and_a_half(name):
    bars = walk(5000)
    # The best of three: a busy machine slows one run, not all of them.
    spent = []
    for _ in range(3):
        start = time.process_time()
        compute(name, bars)
        spent.append(time.process_time() - start)
    assert min(spent) < 1.5


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(), base_url="http://127.0.0.1")


def test_the_terminal_lists_all_fourteen(client):
    listed = {s["name"]: s for s in client.get("/api/indicators").json()}
    ours = {name for name in listed if name.startswith("alpha_")}
    first_four = {"alpha_swings", "alpha_directional_change", "alpha_trendlines", "alpha_fib"}
    assert ours == set(TEN) | first_four
    for name, (title, on_price, _) in TEN.items():
        assert (listed[name]["title"], listed[name]["overlay"]) == (title, on_price)
        most = 4 if name == "alpha_triple_tap" else 3
        assert 1 <= len(listed[name]["params"]) <= most


@pytest.mark.parametrize("name", TEN)
def test_the_candles_route_draws_each(client, name):
    response = client.get(
        "/api/candles",
        params={
            "provider": "demo",
            "symbol": "DEMO:BTC",
            "timeframe": "1h",
            "limit": 500,
            "indicators": name,
        },
    )
    assert response.status_code == 200
    drawn = response.json()["indicators"][name]
    assert drawn["overlay"] is TEN[name][1]
    assert set(drawn["series"]) == set(TEN[name][2])
