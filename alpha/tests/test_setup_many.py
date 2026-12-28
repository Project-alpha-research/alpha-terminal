"""Setup on many markets: one pooled answer from the bars library, each class of market apart.

The library is written by its own `refresh`, in a temporary state folder. Bars given that way are
not cleaned again, so a made-up market of any class can have a bar on every day.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError, scan_setup, setup_many
from alpha_terminal.setup_lab.blocks import DAY_SECONDS, block_days, mean_range, paired_range
from alpha_terminal.terminal_api import TerminalApi

SETUP_VOLUME = 7.0
BROKEN_CLOSE = 666.0
GAIN_BARS = tuple(range(50, 351, 50))
WIDEN = "With few blocks the true range is wider."


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def bars(count: int, setup_bars: tuple[int, ...] = (), closes: Mapping | None = None):
    """Flat prices at 100 except `closes`; the volume marks the bars with the made-up setup."""
    volume, close = np.full(count, 1000.0), np.full(count, 100.0)
    volume[list(setup_bars)] = SETUP_VOLUME
    for bar, price in (closes or {}).items():
        close[bar] = price
    prices = {"open": 100.0, "high": 120.0, "low": 80.0, "close": close, "volume": volume}
    return pd.DataFrame(prices, index=pd.date_range("2020-01-01", periods=count))


def fill(frames: Mapping[tuple[str, str], pd.DataFrame]) -> None:
    known = {Market(*key): CleanBars(frame, 0, {}) for key, frame in frames.items()}
    today = max(frame.index[-1] for frame in frames.values()).date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


def rule(df: pd.DataFrame) -> pd.Series:
    if df.close.iloc[0] == BROKEN_CLOSE:
        raise ValueError("the made-up rule cannot read this market")
    return df.volume == SETUP_VOLUME


def seven_markets() -> dict[tuple[str, str], pd.DataFrame]:
    gain = bars(400, GAIN_BARS, {bar + 5: 110.0 for bar in GAIN_BARS})
    flat = bars(400, GAIN_BARS)
    return {
        **{(f"S{n}", "stock"): gain for n in range(3)},
        **{(f"E{n}", "etf"): flat for n in range(2)},
        **{(f"C{n}/USD", "crypto"): flat for n in range(2)},
    }


def seeded_market(seed: int, count: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, count)))
    frame = bars(count, tuple(range(20, count, 21)))
    return frame.assign(open=np.r_[100.0, close[:-1]], close=close)


def width(result, group: str, horizon: int) -> float:
    low, high = result.data["groups"][group]["horizons"][horizon]["range"]
    return high - low


def test_block_days_are_whole_weeks_that_hold_the_horizon() -> None:
    assert {h: block_days(h) for h in (1, 3, 5, 10, 20)} == {1: 7, 3: 7, 5: 14, 10: 21, 20: 35}
    with pytest.raises(ValueError, match="1 or more"):
        block_days(0)


@pytest.mark.parametrize("copies", [1, 50])
def test_the_range_does_not_shrink_when_one_event_is_seen_many_times(copies: int) -> None:
    values = np.random.default_rng(1).normal(0.01, 0.05, 30)
    ts = 1577836800 + np.arange(30) * 21 * DAY_SECONDS
    found, blocks = mean_range(np.tile(ts, copies), np.tile(values, copies), 14, "x")
    assert found == pytest.approx((-0.008579, 0.020654), abs=1e-6)
    assert blocks == 30


def test_one_block_has_no_range() -> None:
    ts = np.array([0, 1, 2]) * DAY_SECONDS
    every = np.array([True, True, True])
    assert mean_range(ts, np.ones(3), 14, "x") == (None, 1)
    assert paired_range(ts, np.ones(3), np.ones(3), every, every, 14, "x") == (None, 1)


def test_a_paired_range_reads_both_sides_from_the_same_blocks() -> None:
    ts = np.arange(60) * 7 * DAY_SECONDS
    values = np.random.default_rng(1).normal(0, 0.05, 60)
    every = np.ones(60, dtype=bool)
    # The noise is on both sides, so only the constant difference is left.
    found, blocks = paired_range(ts, values + 0.01, values, every, every, 14, "x")
    assert found == pytest.approx((0.01, 0.01), abs=1e-12)
    assert blocks == 30


def test_one_event_on_fifty_markets_keeps_the_width_of_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moves = np.random.default_rng(1).normal(0.01, 0.05, 30)
    matches = tuple(range(20, 20 + 30 * 21, 21))
    frame = bars(700, matches, {m + 5: 100 * (1 + r) for m, r in zip(matches, moves, strict=True)})
    fill({("S00", "stock"): frame})
    one = setup_many(rule)
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "fifty"))
    fill({(f"S{n:02}", "stock"): frame for n in range(50)})
    fifty = setup_many(rule)
    rows = [r.data["groups"]["stock"]["horizons"][5] for r in (one, fifty)]
    assert [(r["markets"], r["n"], r["weeks"], r["blocks"]) for r in rows] == [
        (1, 30, 30, 30),
        (50, 1500, 30, 30),
    ]
    assert width(one, "stock", 5) > 0.02
    assert width(fifty, "stock", 5) == pytest.approx(width(one, "stock", 5), abs=1e-9)


def test_a_gain_in_stocks_only_stays_with_the_stocks() -> None:
    fill(seven_markets())
    result = setup_many(rule, name="pullback")
    groups = result.data["groups"]
    assert list(groups) == ["stock", "etf", "crypto"]
    five = {g: groups[g]["horizons"][5] for g in groups}
    assert [(r["markets"], r["n"]) for r in five.values()] == [(3, 21), (2, 14), (2, 14)]
    assert five["stock"]["mean"] == pytest.approx(0.098, abs=1e-9)
    assert five["stock"]["share_above"] == 1.0
    assert five["stock"]["diff"] == pytest.approx(0.098 - five["stock"]["random_mean"], abs=1e-9)
    for group in ("etf", "crypto"):
        assert five[group]["mean"] == pytest.approx(-0.002, abs=1e-9)
        assert five[group]["diff"] == pytest.approx(0, abs=1e-9)
        assert five[group]["share_above"] == 0.0
    for group in groups.values():
        assert group["horizons"][20]["mean"] == pytest.approx(-0.002, abs=1e-9)
    text = str(result)
    assert 'Setup on many markets "pullback"' in text
    assert [text.index(f"\n{word} (") for word in ("stocks", "ETFs", "coins")] == sorted(
        text.index(f"\n{word} (") for word in ("stocks", "ETFs", "coins")
    )
    assert "h=5 n=21 (3 markets, 7 weeks) mean +9.80% " in text
    assert "about half by luck alone" in text
    assert text.count(WIDEN) == 1
    assert "lost money after costs: stocks h=20; ETFs h=5, h=20; coins h=5, h=20" in text
    assert "cannot be told apart from random dates: ETFs h=5, h=20; coins h=5, h=20" in text


def test_the_parts_and_the_years_hold_every_match() -> None:
    fill(seven_markets())
    result = setup_many(rule)
    stocks = result.data["groups"]["stock"]
    five = stocks["horizons"][5]
    # 400 days: the recent part starts at bar 266; the bars after 50 to 250 are before it.
    assert (five["earlier"]["n"], five["recent"]["n"]) == (15, 6)
    # 2020 has 366 days, so bar 350 is in it too.
    assert {year: part["n"] for year, part in stocks["years"].items()} == {2020: 21}
    assert stocks["years"][2020]["mean"] == pytest.approx(five["diff"])
    assert f"by year, h=5: 2020 {five['diff'] * 100:+.2f}% n=21" in str(result)


def test_another_class_gets_a_group_of_its_own() -> None:
    fill({**seven_markets(), ("EUR/USD", "forex"): bars(400, GAIN_BARS)})
    result = setup_many(rule)
    assert list(result.data["groups"]) == ["stock", "etf", "crypto", "forex"]
    assert "\nforex (" in str(result)


@pytest.mark.parametrize(
    ("asked", "held"),
    [("stocks", "stock"), ("ETFs", "etf"), ("coins", "crypto"), ("etf", "etf")],
)
def test_one_class_can_be_asked_for(asked: str, held: str) -> None:
    fill(seven_markets())
    assert list(setup_many(rule, group=asked).data["groups"]) == [held]


def test_a_class_the_library_does_not_hold_is_named() -> None:
    fill(seven_markets())
    with pytest.raises(SetupLabError, match="'moon'.*all, stocks, ETFs, coins"):
        setup_many(rule, group="moon")
    assert read_rows() == []


def test_matches_in_one_block_of_days_have_no_range() -> None:
    fill({("A", "stock"): bars(60, (20,)), ("B", "stock"): bars(60, (20,))})
    text = str(setup_many(rule, horizons=(5,)))
    assert "no range: all matches fall in one block of days" in text


def test_bars_after_the_horizon_change_no_earlier_match_and_no_earlier_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def jumped(df: pd.DataFrame) -> pd.Series:
        return df.close > df.close.shift(1) * 1.03

    before = seeded_market(3)
    after = pd.concat([before[:401], seeded_market(4)[401:]])
    found = []
    for name, frame in (("before", before), ("after", after)):
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / name))
        fill({("A", "stock"): frame})
        (market,) = setup_many(jumped, warmup=3).data["per_market"]
        found.append(market)
    one, two = found
    assert one["match_bars"] != two["match_bars"]
    assert [b for b in one["match_bars"] if b <= 400] == [b for b in two["match_bars"] if b <= 400]
    for h in (5, 20):
        kept = sum(b + h <= 400 for b in one["match_bars"])
        assert kept > 5
        assert one["horizons"][h]["returns"][:kept] == two["horizons"][h]["returns"][:kept]


def test_a_rule_that_reads_the_next_bar_is_flagged_with_the_market_name() -> None:
    fill({(f"S{n}", "stock"): seeded_market(n) for n in range(4)})
    result = setup_many(lambda df: df.close.shift(-1) > df.close * 1.02)
    assert len(result.data["lookahead"]) == 3
    symbol, check = next(iter(result.data["lookahead"].items()))
    assert f"{symbol}: Look-ahead suspected at bar {check['flags'][0]}: the rule gave" in str(
        result
    )
    # Many bars are flagged: what does not fit is counted, never dropped in silence.
    assert "more look-ahead sentences are left out" in str(result)
    assert len(str(result)) < 3000
    clean = setup_many(rule)
    assert "Look-ahead" not in str(clean)


def test_a_rule_that_fails_on_a_cut_copy_does_not_lose_the_answer() -> None:
    def needs_every_bar(df: pd.DataFrame) -> pd.Series:
        if len(df) < 400:
            raise TypeError("too few bars")
        return rule(df)

    fill(seven_markets())
    text = str(setup_many(needs_every_bar))
    assert "S0: Look-ahead check: the rule raised an error on 7 of 7 cut copies" in text


def test_one_call_is_one_ledger_row() -> None:
    fill(seven_markets())
    text = str(setup_many(rule, name="pullback", group="all", commission_pct=0))
    (row,) = read_rows()
    assert (row["source"], row["kind"], row["symbol"]) == ("setup_many", "setup_many", "library")
    assert (row["variants"], row["market"]) == (14, "LIBRARY|1d")
    assert row["options"]["group"] == "all"
    assert (row["options"]["name"], row["options"]["horizons"]) == ("pullback", [5, 20])
    assert len(row["look_key"]) == 64
    assert "Recorded as run 1, 14 tries (7 markets, 2 horizons)." in text
    assert "not after costs" in text
    assert runs_frame([row])["kind"].tolist() == [9]
    assert headline_lines(row)[0].startswith("Last run: run 1, Setup on many markets, ")


def test_a_ledger_that_cannot_be_written_still_gives_the_answer() -> None:
    fill(seven_markets())
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = str(setup_many(rule))
    assert "mean +9.80%" in text
    assert "Not recorded; not in the try count." in text
    assert "Recorded as run" not in text


@pytest.mark.parametrize(("ask", "tries"), [(setup_many, 14), (scan_setup, 7)])
def test_each_new_look_adds_its_tries_and_the_same_look_adds_none(
    ask: Callable, tries: int
) -> None:
    def other(df: pd.DataFrame) -> pd.Series:
        return rule(df).shift(1, fill_value=False)

    def counted() -> int:
        return earlier_looks(read_rows(), "LIBRARY|1d", "another look")[0]

    fill(seven_markets())
    ask(rule)
    assert counted() == tries
    ask(rule)
    assert counted() == tries
    ask(other)
    assert counted() == 2 * tries


def test_the_settings_are_part_of_the_look() -> None:
    fill(seven_markets())
    for options in ({}, {"warmup": 3}, {"horizons": (5,)}, {"commission_pct": 0.2}):
        setup_many(rule, **options)
    setup_many(rule, group="stocks")
    scan_setup(rule)
    scan_setup(rule, within=3)
    assert len({row["look_key"] for row in read_rows()}) == 7


def test_markets_that_cannot_be_used_are_counted_and_the_rest_is_answered(state: Path) -> None:
    zero = bars(400, GAIN_BARS)
    zero.iloc[3, 0] = 0.0
    broken = bars(400, GAIN_BARS, {0: BROKEN_CLOSE})
    extra = {"BROKEN": broken, "NEW": bars(4), "NOFILE": zero, "ZERO": zero}
    fill({**seven_markets(), **{(s, "stock"): frame for s, frame in extra.items()}})
    (state / "bars" / "NOFILE.csv.gz").unlink()
    result = setup_many(rule, warmup=5)
    text = str(result)
    assert "mean +9.80%" in text
    assert "Markets read: 7. Skipped: 1 with too few bars, 1 where the rule raised an error" in text
    assert "1 with a bars file that cannot be read" in text
    assert "1 with a missing or zero open price" in text
    assert "First error, on BROKEN: the made-up rule cannot read this market (ValueError)." in text
    assert "Library's last day: 2021-02-03. UTC days; stock lists hold survivors only." in text
    assert "0.10% a side (default)" in text
    assert read_rows()[0]["variants"] == 14


def test_a_rule_that_fails_everywhere_gives_the_reason_and_no_figures() -> None:
    fill(seven_markets())
    text = str(setup_many(lambda df: df.nothing))
    assert text.startswith("No market could be read, so there are no figures.")
    assert "(AttributeError)" in text
    assert read_rows() == []


def test_no_time_is_one_sentence_and_no_row() -> None:
    fill(seven_markets())
    result = setup_many(rule, seconds=0)
    assert str(result) == (
        "The 0 seconds were used up before one market was read, so there are no figures; "
        "7 markets are left."
    )
    assert result.data["left"] == 7
    assert read_rows() == []


def test_when_the_time_is_used_up_the_markets_read_are_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(100))
    monkeypatch.setattr("alpha_terminal.setup_lab.scan.monotonic", lambda: float(next(clock)))
    fill(seven_markets())
    result = setup_many(rule, seconds=4)
    assert (result.data["markets"], result.data["left"]) == (3, 4)
    assert "The 4 seconds were used up: 4 markets are left and not in this answer." in str(result)
    assert read_rows()[0]["variants"] == 6


def test_one_market_and_one_horizon_is_one_try() -> None:
    fill({("A", "stock"): bars(400, GAIN_BARS)})
    text = str(setup_many(rule, horizons=(5,)))
    assert "Recorded as run 1, 1 try (1 market, 1 horizon)." in text
    assert "1 market is left." in str(setup_many(rule, seconds=0))


def test_an_empty_library_is_the_sentence_of_the_scan() -> None:
    assert str(setup_many(rule)) == str(scan_setup(rule))
    assert read_rows() == []


def test_a_setup_with_no_match_is_still_an_answer() -> None:
    fill(seven_markets())
    text = str(setup_many(lambda df: df.volume < 0))
    assert text.count("n=0 no complete matches") == 6
    assert read_rows()[0]["variants"] == 14


def test_a_long_answer_drops_the_year_lines_and_says_so() -> None:
    classes = ("stock", "etf", "crypto", "forex")
    fill({(f"{c}{n}", c): seeded_market(n, 6000) for c in classes for n in range(2)})
    result = setup_many(rule, name="n" * 500)
    text = str(result)
    assert len(text) < 3000
    assert "by year" not in text
    assert "The lines by calendar year are left out" in text
    assert len(result.data["groups"]["forex"]["years"]) == 17
    assert text.count("h=5 n=") == text.count("h=20 n=") == 4


@pytest.mark.parametrize("options", [{"warmup": -1}, {"horizons": (0,)}, {"horizons": ()}])
def test_an_impossible_window_is_named(options: dict) -> None:
    with pytest.raises(SetupLabError, match="warmup must be 0 or more"):
        setup_many(rule, **options)


def test_one_horizon_may_be_a_plain_number() -> None:
    fill(seven_markets())
    one, many = (setup_many(rule, horizons=h) for h in (5, (5,)))
    assert one.data["groups"] == many.data["groups"]
    assert list(one.data["groups"]["stock"]["horizons"]) == [5]
