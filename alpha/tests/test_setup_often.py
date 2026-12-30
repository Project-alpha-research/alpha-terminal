"""A rule that is true often, such as "every Tuesday": which days count, and what the range says.

The base market has 100 daily bars with the open at 100 and no commission. The close is 101 on the
bars 1, 6, 11 and so on, and the rule is true on the bar before each of them. As one endless chain
of matches within 10 bars it gave one match; counted as trades that do not overlap it gives 20.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.setup_page import setup_document
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import (
    compare_setup,
    confirm_setup,
    scan_setup,
    setup_lab,
    setup_many,
    show_setup,
    study,
    trade_setup,
    when_it_works,
)
from alpha_terminal.setup_lab.controls import (
    EVENTS,
    TRADES,
    counted_as,
    eligible_returns,
    held_share_and_width,
    kept_matches,
    sample_dates,
)
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

DAY = 86400
START = 1577836800  # 2020-01-01
FIFTHS = list(range(0, 100, 5))
NEW_READINGS = ("counted", "match_runs")
IN_TWENTY_RUNS = "20 bars met the rule, in 20 separate runs of days"


def bars_of(opened, close) -> pd.DataFrame:
    opened, close = np.broadcast_arrays(np.asarray(opened, dtype=float), close)
    return pd.DataFrame(
        {
            "ts": START + np.arange(len(close)) * DAY,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
    )


def base(count: int = 100) -> pd.DataFrame:
    return bars_of(100.0, np.where(np.arange(count) % 5 == 1, 101.0, 100.0))


def walk(count: int, seed: int = 5, extra: np.ndarray | float = 0.0) -> pd.DataFrame:
    """A random walk of 1% a day that opens at the close before; `extra` is added to each move."""
    moves = np.random.default_rng(seed).normal(0, 0.01, count) + extra
    close = 100 * np.exp(np.cumsum(moves))
    return bars_of(np.r_[100.0, close[:-1]], close)


def fifths(df: pd.DataFrame) -> pd.Series:
    return pd.Series(df.index % 5 == 0)


def at(*bars: int) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda df: pd.Series(df.index.isin(bars))


def lab(df: pd.DataFrame, rule=fifths, **options):
    return setup_lab(df, rule, symbol="SPY", **({"commission_pct": 0} | options))


# --- the choice and the matches kept ------------------------------------------------------------


@pytest.mark.parametrize(
    ("markets", "way"),
    [
        ([FIFTHS], TRADES),  # 1 separate match, room for 7
        ([[*range(3), *range(30, 33), *range(60, 63)]], EVENTS),  # 3 and 3
        ([list(range(22))], EVENTS),  # 1 and 2
        ([list(range(23))], TRADES),  # 1 and 3
        ([[0, 8, 16, 30, 41]], EVENTS),  # 3 and 4
        ([[]], EVENTS),
        ([list(range(23)), [0, 50, 80]], EVENTS),  # 4 and 6
    ],
)
def test_the_way_to_count(markets: list[list[int]], way: str) -> None:
    assert counted_as(*markets) == way


def test_the_next_match_counts_from_h_bars_after_the_last_one_kept() -> None:
    assert kept_matches(FIFTHS, TRADES, 1) == kept_matches(FIFTHS, TRADES, 5) == FIFTHS
    assert kept_matches(FIFTHS, TRADES, 6) == list(range(0, 100, 10))
    assert kept_matches(FIFTHS, TRADES, 20) == [0, 20, 40, 60, 80]
    assert kept_matches(FIFTHS, EVENTS, 1) == [0]


def test_later_bars_change_no_earlier_kept_match() -> None:
    for horizon in (1, 5, 6, 20):
        early, late = (kept_matches(bars, TRADES, horizon) for bars in (FIFTHS[:12], FIFTHS))
        assert late[: len(early)] == early


def test_the_prices_choose_neither_the_way_nor_the_matches() -> None:
    one, two = (lab(df).data for df in (base(), walk(100)))
    assert one["counted"] == two["counted"] == TRADES
    assert one["match_bars"] == two["match_bars"] == FIFTHS
    assert [r["n"] for r in one["horizons"].values()] == [r["n"] for r in two["horizons"].values()]


def test_the_spacing_of_random_dates_can_be_asked() -> None:
    picked = sample_dates(np.arange(9), 3, np.random.default_rng(1), 5, spacing=4)
    assert picked.tolist() == [[0, 4, 8]] * 5
    with pytest.raises(ValueError, match="need 4, capacity 3"):
        sample_dates(np.arange(9), 4, np.random.default_rng(1), spacing=4)


# --- the study ----------------------------------------------------------------------------------


def test_setup_lab_counts_trades_that_do_not_overlap() -> None:
    result = lab(base(), horizons=(1, 5, 20))
    rows = result.data["horizons"]
    assert [rows[h]["n"] for h in (1, 5, 20)] == [20, 19, 4]
    assert [rows[h]["too_recent"] for h in (1, 5, 20)] == [0, 1, 1]
    assert [rows[h]["mean"] for h in (1, 5, 20)] == pytest.approx([0.01, 0, 0])
    assert rows[1]["random_mean"] == pytest.approx(0.01 * 20 / 99, abs=2e-4)
    assert rows[1]["range"] is not None
    assert rows[20]["range"] is None
    data = result.data
    assert (data["counted"], data["separate"], data["match_runs"]) == (TRADES, 1, 20)
    assert "h=20: 4 matches are too few for a range" in result.text
    assert "(no range: too few matches)" in result.text
    assert "Share of the days in the market: h=1 20%, h=5 96%, h=20 81%." in result.text
    assert f"Matches: {IN_TWENTY_RUNS}." in result.text
    assert "only 1 would be left" in result.text
    assert "spaced as the trades are" in result.text
    assert "more than 10 bars apart" not in result.text


def test_the_saved_page_says_how_the_days_were_counted() -> None:
    result = lab(base(), horizons=(1, 5, 20))
    row = read_rows()[0]
    kept = row["readings"]
    assert (kept["counted"], kept["match_runs"], kept["matches"]) == (TRADES, 20, 1)
    page = json.dumps(setup_document("Fifths", row, "def rule(df): ...", [], []))
    assert IN_TWENTY_RUNS in page and IN_TWENTY_RUNS in result.text
    assert "held 1 bar 20%, held 5 bars 96%, held 20 bars 81%" in page
    assert "spaced as the trades are" in page


def test_a_stored_row_from_before_this_count_prints_the_same_page() -> None:
    lab(base(), at(20, 60), horizons=(1,))
    row = read_rows()[0]
    old = row | {"readings": {k: v for k, v in row["readings"].items() if k not in NEW_READINGS}}
    now, then = (setup_document("Two", r, "def rule(df): ...", [], []) for r in (row, old))
    assert now == then
    page = json.dumps(then)
    assert "2 bars met the rule; 2 separate matches (a bar within 10 bars of the previous" in page
    assert "more than 10 bars apart, 2000 draws, seed 7." in page


def test_a_rule_that_is_always_true_is_the_same_as_holding() -> None:
    result = lab(walk(300), lambda df: df.close > 0, horizons=(1,))
    row = result.data["horizons"][1]
    assert (row["n"], row["diff"], row["range"], row["held_share"]) == (299, 0, (0, 0), 1)
    assert "h=1 100%" in result.text


def test_nine_matches_have_no_range_and_ten_have_one() -> None:
    for count in (9, 10):
        row = lab(walk(300), at(*range(0, 20 * count, 20)), horizons=(1,)).data["horizons"][1]
        assert (row["n"], row["range"] is not None) == (count, count == 10)


# --- the width of the range ---------------------------------------------------------------------


@pytest.mark.parametrize(("outside", "factor"), [(0.01, 0.8660), (0.02, 1.1456)])
def test_the_width_factor_by_hand(outside: float, factor: float) -> None:
    returns = np.empty(40)
    taken = np.arange(0, 40, 4)
    others = np.setdiff1d(np.arange(40), taken)
    returns[taken] = 0.01 * (-1.0) ** np.arange(10)
    returns[others] = outside * (-1.0) ** np.arange(30)
    share, found = held_share_and_width((np.arange(40), returns), taken, 1, 1)
    assert (share, found) == (0.25, pytest.approx(factor, abs=5e-5))
    # Equal returns of the matches are no spread to divide by, also when they differ in rounding.
    returns[taken] = 0.01 + 1e-17 * np.arange(10)
    assert held_share_and_width((np.arange(40), returns), taken, 1, 1)[1] == pytest.approx(
        0.8660, abs=5e-5
    )


def test_a_planted_edge_on_every_fifth_bar_is_seen() -> None:
    result = lab(walk(1500, extra=np.where(np.arange(1500) % 5 == 1, 0.004, 0.0)), horizons=(1,))
    row = result.data["horizons"][1]
    assert row["n"] == 300
    assert row["range"][0] > 0


def holds_zero(rule: Callable, spread: Callable, horizon: int) -> float:
    """In what share of 400 markets without an edge the range of the trades holds 0."""
    held, count = 0, 1500
    for seed in range(400):
        rng = np.random.default_rng(seed)
        true_bars = np.flatnonzero(rule(rng, count)).tolist()
        assert counted_as(true_bars) == TRADES
        close = 100 * np.exp(np.cumsum(rng.normal(0, 1, count) * spread(count)))
        usable = eligible_returns(np.r_[100.0, close[:-1]], close, 0, horizon, 0.0)
        kept = kept_matches(true_bars, TRADES, horizon)
        row = study.horizon_figures(
            np.arange(count) * DAY, kept, usable, horizon, str(seed), TRADES
        )
        held += row["range"][0] <= 0 <= row["range"][1]
    return held / 400


def test_the_range_holds_zero_in_about_95_of_100_markets_without_an_edge() -> None:
    share = holds_zero(lambda rng, n: rng.random(n) < 0.25, lambda n: 0.01, 5)
    assert 0.93 <= share <= 0.98


def test_a_rule_that_picks_calm_days_has_a_range_that_is_wide_enough() -> None:
    def calm(n: int) -> np.ndarray:
        return np.arange(n) // 50 % 2 == 0

    def after(n: int) -> np.ndarray:
        return np.where(np.r_[False, calm(n)[:-1]], 0.005, 0.015)

    assert 0.91 <= holds_zero(lambda rng, n: calm(n), after, 1) <= 0.98


# --- the other calls on one market --------------------------------------------------------------


def test_trade_setup_takes_each_match_that_comes_when_no_trade_is_open() -> None:
    flat = bars_of(np.full(100, 100.0), 100.0)
    five, seven = (
        trade_setup(flat, fifths, symbol="SPY", stop_pct=5, max_bars=n, commission_pct=0)
        for n in (5, 7)
    )
    for result, wanted in ((five, (19, 0, 1)), (seven, (10, 9, 0))):
        row = result.data["trades"]
        assert (row["n"], result.data["dropped_open"], row["too_recent"]) == wanted
    assert [trade["bar"] for trade in seven.data["trade_list"]] == list(range(0, 100, 10))
    assert "the next match counts when the trade before has ended." in five.text
    assert "same exits, spaced as the trades are" in five.text


def test_the_range_of_trades_counts_the_bars_that_were_really_held() -> None:
    result = trade_setup(walk(1500), fifths, symbol="SPY", stop_pct=1, commission_pct=0)
    row, trades = result.data["trades"], result.data["trade_list"]
    assert min(trade["held"] for trade in trades) < 10
    # 1,490 usable bars and the 9 bars that the last of them can be held after it.
    assert row["held_share"] == pytest.approx(sum(t["held"] for t in trades) / 1499)
    low, high = row["range"]
    assert low < row["diff"] < high


def test_compare_setup_counts_the_shuffled_copies_in_the_same_way() -> None:
    result = compare_setup(walk(100), fifths, symbol="SPY", horizon=5, commission_pct=0)
    assert result.data["horizons"][5]["n"] == 19
    assert result.data["shuffled"]["with_match"] == 200
    assert IN_TWENTY_RUNS in result.text


def test_plain_drift_gets_the_width_of_the_random_dates() -> None:
    result = compare_setup(walk(1500), fifths, symbol="SPY", horizon=5, commission_pct=0, seconds=0)
    drift, dates = result.data["lines"]["drift"]["range"], result.data["horizons"][5]["range"]
    assert np.ptp(drift) == pytest.approx(np.ptp(dates), rel=0.1)
    always = compare_setup(
        walk(300), lambda df: df.close > 0, symbol="SPY", horizon=1, commission_pct=0, seconds=0
    )
    assert (always.data["lines"]["drift"]["diff"], always.data["lines"]["drift"]["range"]) == (
        0,
        (0, 0),
    )


def test_when_it_works_leaves_out_the_bars_since_the_last_match() -> None:
    result = when_it_works(base(), fifths, symbol="SPY", horizon=20, commission_pct=0)
    assert len(result.data["matches"]) == 4
    assert "so the p values can be too large" in result.text
    assert "too small" not in result.text
    assert "bars since the last match" not in result.data["questions"]
    assert "Bars since the last match is left out: the days of the rule lie" in result.text
    assert "last match 11" not in result.text
    one = when_it_works(base(), fifths, symbol="SPY", horizon=1, commission_pct=0)
    assert "p values can be too large" not in one.text


# --- the bars library ---------------------------------------------------------------------------


def fill(frames: dict[str, pd.DataFrame], asset_class: str) -> None:
    known = {
        Market(symbol, asset_class): CleanBars(
            frame.set_index(pd.to_datetime(frame["ts"], unit="s")).drop(columns="ts"), 0, {}
        )
        for symbol, frame in frames.items()
    }
    last = max(clean.frame.index[-1] for clean in known.values())
    today = last.date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


def marked(frame: pd.DataFrame, *bars: int) -> pd.DataFrame:
    """The volume marks the bars of the rule, so that each market can have its own."""
    volume = np.full(len(frame), 1000.0)
    volume[list(bars)] = 7.0
    return frame.assign(volume=volume)


def is_marked(df: pd.DataFrame) -> pd.Series:
    return df.volume == 7.0


def test_the_past_of_a_scan_is_that_of_setup_lab() -> None:
    frame = marked(walk(101), *range(0, 101, 5))
    fill({"AAA": frame}, "crypto")
    result = scan_setup(is_marked)
    (match,) = result.data["matches"]
    past = match["past"]
    own = setup_lab(frame, is_marked, symbol="AAA", horizons=(5,)).data["horizons"][5]
    assert past["n"] == 20
    for key in ("n", "mean", "random_mean", "range"):
        assert past[key] == own[key]
    assert (past["too_recent"], own["too_recent"]) == (0, 1)
    said = "; days close together, so trades that do not overlap are counted"
    assert said in result.text


def test_setup_many_counts_each_class_in_one_way() -> None:
    fill({"AAA": marked(base(), *FIFTHS), "BBB": marked(base(), *FIFTHS)}, "stock")
    stocks = setup_many(is_marked, "stocks", commission_pct=0)
    group = stocks.data["groups"]["stock"]
    assert group["counted"] == TRADES
    assert (group["horizons"][5]["n"], group["horizons"][20]["n"]) == (38, 8)
    assert group["horizons"][20]["range"] is None
    head = "stocks (2 read; days close together, so trades that do not overlap are counted)"
    assert head in stocks.text
    assert "(no range: too few matches)" in stocks.text
    assert "8 matches are too few for a range: stocks h=20" in stocks.text


def test_setup_many_is_not_led_by_one_market_with_a_long_run() -> None:
    fill({"AAA": marked(base(), *range(23)), "BBB": marked(base(), 0, 50, 80)}, "etf")
    result = setup_many(is_marked, "ETFs", commission_pct=0)
    group = result.data["groups"]["etf"]
    assert (group["counted"], group["horizons"][5]["n"]) == (EVENTS, 4)
    assert "ETFs (2 read)" in result.text


# --- the pictures -------------------------------------------------------------------------------


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def test_confirm_setup_draws_matches_and_near_misses(api: TerminalApi) -> None:
    conditions = {"a fifth bar": fifths, "a price": lambda df: df.close > 0}
    text = confirm_setup(conditions, walk(600), symbol="SPY", name="fifths", api=api)
    assert "120 bars met the rule, in 120 separate runs of days" in text
    assert "Missed only: a fifth bar: 480" in text
    assert "\nNear misses:\n" in text
    drawn = re.search(r"\(match: (\d+), near miss: (\d+)", text)
    assert drawn is not None
    assert (int(drawn[1]), int(drawn[2]) > 0) == (8, True)


def test_show_setup_draws_no_neighbouring_days(api: TerminalApi) -> None:
    text = show_setup(base(), fifths, symbol="SPY", name="fifths", commission_pct=0, api=api)
    assert text.startswith("Charts drawn: 5. ")
    page = json.dumps(api.get("/api/notebooks/" + api.get("/api/notebooks")[0]["id"]))
    assert "Matches drawn: 5, each at least 20 bars after the one before, newest first" in page
    assert IN_TWENTY_RUNS in page
